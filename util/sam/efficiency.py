"""SAM 实验的效率统计（Params / Comm. / Memory），口径同 BENCHMARK_PROTOCOL.md。

- Params：客户端可训练参数量；百分比分母为原版完整 SAM 的参数量，不含后加的输出头。
  Ditto 计入每客户端两套独立可训练参数，另报单模型推理用量及各分支成本。
- Comm.：全部可见客户端的上下行张量字节数（numel × element_size），按轮累加；有私有参数的方法
  在评估前为构造/下发全局模型交换的额外参数也计入 evaluation_*，包括 FedSA 的 B/H
  和 FedSPU 的全局编码器补集。GA另计每客户端两个FP64反馈分数。
  已在训练广播中下发的共享参数不重复计费；不含初始骨干分发、普通报告指标及检查点I/O。
- Memory：各客户端训练及参数选择阶段 PyTorch 峰值已分配显存的最大值，扣除与该客户端无关的
  常驻张量；不含评估峰值，也不是 reserved 或 nvidia-smi 读数。
- GPS 的一次性梯度选参与掩码广播计入总通信，另记selection_*；不增加训练轮次。
"""
import itertools
import time
from contextlib import contextmanager

import torch


def format_bytes(n_bytes):
    value = float(n_bytes)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024.0 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024.0


def format_params(trainable, reference):
    """例如 93.6M(99.85%)；不足 0.1M 时保留三位小数（如 Prompt 方法的 0.047M），避免显示成 0.0M。"""
    digits = 1 if trainable >= 1e5 else 3
    return f'{trainable / 1e6:.{digits}f}M({100.0 * trainable / reference:.2f}%)'


class SAMEfficiencyTracker:
    def __init__(self, model, visible_client_ids, reference_params, client_parameter_copies=1,
                 track_server=False, parameter_activity=None, branch_activity=None):
        self._model = model
        self._parameter_activity = parameter_activity
        self._branch_activity = branch_activity
        self.visible_client_ids = list(visible_client_ids)
        self.trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.total_params = sum(p.numel() for p in model.parameters())
        self.trainable_params_per_model = self.trainable_params
        self.client_parameter_copies = int(client_parameter_copies)
        self.total_params += self.trainable_params * (self.client_parameter_copies - 1)
        self.trainable_params *= self.client_parameter_copies
        self.server_enabled = track_server
        self.server_steps = 0
        self.server_seconds = 0.0
        self.server_peak_cuda_bytes = 0
        self.reference_params = int(reference_params)
        self.completed_rounds = 0
        self.upload_bytes = 0
        self.download_bytes = 0
        self.evaluation_upload_bytes = 0
        self.evaluation_download_bytes = 0
        self.client_peak_bytes = {c: 0 for c in self.visible_client_ids}
        self.selection_recorded = False
        self.selection_upload_bytes = self.selection_download_bytes = 0
        self.selection_client_costs = {}
        self.selection_statistics = None

    @contextmanager
    def track_client(self, client_id, device):
        """统计一个客户端一轮本地训练的显存峰值。"""
        device = torch.device(device)
        if device.type != 'cuda' or not torch.cuda.is_available():
            yield
            return
        if device.index is None:
            # 'cuda' 不带编号时和参数所在的 'cuda:0' 比较不相等，先补上当前设备号
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.synchronize(device)
        model_bytes = sum(t.numel() * t.element_size()
                          for t in itertools.chain(self._model.parameters(), self._model.buffers())
                          if t.device == device)
        unrelated = max(0, torch.cuda.memory_allocated(device) - model_bytes)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            yield
        finally:
            torch.cuda.synchronize(device)
            peak = max(0, torch.cuda.max_memory_allocated(device) - unrelated)
            self.client_peak_bytes[client_id] = max(self.client_peak_bytes[client_id], peak)

    @contextmanager
    def track_server(self, device):
        """Server KD + its validation, measured separately from client memory."""
        device = torch.device(device)
        cuda = device.type == 'cuda' and torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize(device)
                self.server_peak_cuda_bytes = max(
                    self.server_peak_cuda_bytes, torch.cuda.max_memory_allocated(device))
            self.server_seconds += time.perf_counter() - started

    def _server_state(self):
        if not self.server_enabled:
            return {}
        return {'server_steps': self.server_steps, 'server_seconds': self.server_seconds,
                'server_peak_cuda_bytes': self.server_peak_cuda_bytes}

    @contextmanager
    def track_selection_client(self, client_id, device):
        """Selection is part of client deployment peak and is reported separately."""
        started = time.perf_counter()
        with self.track_client(client_id, device):
            yield
        self.selection_client_costs[client_id] = {
            'seconds': time.perf_counter() - started,
            'peak_cuda_bytes': self.client_peak_bytes[client_id]}

    def record_selection(self, payloads, statistics):
        if self.selection_recorded or self.completed_rounds:
            raise ValueError('Selection communication must be recorded once before training rounds')
        if sorted(payloads) != sorted(self.visible_client_ids):
            raise ValueError('Selection payloads must cover exactly the source clients')
        self.selection_upload_bytes = sum(up for up, _ in payloads.values())
        self.selection_download_bytes = sum(down for _, down in payloads.values())
        self.upload_bytes += self.selection_upload_bytes
        self.download_bytes += self.selection_download_bytes
        self.selection_statistics = statistics
        self.selection_recorded = True

    def _selection_state(self):
        if not self.selection_recorded:
            return {}
        return {'selection_recorded': True, 'selection_upload_bytes': self.selection_upload_bytes,
                'selection_download_bytes': self.selection_download_bytes,
                'selection_client_costs': self.selection_client_costs,
                'selection_statistics': self.selection_statistics}

    def complete_round(self, payloads):
        """记一轮通信。payloads: {客户端编号: (上传字节, 下载字节)}，须覆盖全部可见客户端。"""
        if sorted(payloads) != sorted(self.visible_client_ids):
            raise ValueError('communication payloads must cover exactly the visible clients')
        self.upload_bytes += sum(up for up, _ in payloads.values())
        self.download_bytes += sum(down for _, down in payloads.values())
        self.completed_rounds += 1

    def record_evaluation(self, payloads):
        """记一次评估前的额外传输（如 FedSA-LoRA 上传私有 B），计入总通信量，不增加轮数。"""
        if sorted(payloads) != sorted(self.visible_client_ids):
            raise ValueError('evaluation payloads must cover exactly the visible clients')
        up = sum(up for up, _ in payloads.values())
        down = sum(down for _, down in payloads.values())
        self.upload_bytes += up
        self.download_bytes += down
        self.evaluation_upload_bytes += up
        self.evaluation_download_bytes += down

    def snapshot(self):
        result = {
            'completed_rounds': self.completed_rounds,
            'trainable_params': self.trainable_params,
            'total_params': self.total_params,
            'reference_params': self.reference_params,
            'params': format_params(self.trainable_params, self.reference_params),
            'upload_bytes': self.upload_bytes,
            'download_bytes': self.download_bytes,
            'comm_bytes': self.upload_bytes + self.download_bytes,
            'evaluation_upload_bytes': self.evaluation_upload_bytes,
            'evaluation_download_bytes': self.evaluation_download_bytes,
            'client_peak_cuda_bytes': {str(c): v for c, v in self.client_peak_bytes.items()},
            'peak_cuda_bytes': max(self.client_peak_bytes.values(), default=0),
            **({'client_parameter_copies': self.client_parameter_copies,
                'trainable_params_per_model': self.trainable_params_per_model}
               if self.client_parameter_copies != 1 else {}),
            **self._server_state(),
            **self._selection_state(),
        }
        if self._parameter_activity is not None:
            activity = self._parameter_activity()
            result['trainable_params'] = activity['active_parameters']
            result['params'] = format_params(activity['active_parameters'], self.reference_params)
            result['selective_activity'] = activity
            result['gradient_candidate_params'] = activity['gradient_candidate_parameters']
        if self._branch_activity is not None:
            result.update(self._branch_activity())
        return result

    def state_dict(self):
        return {
            'completed_rounds': self.completed_rounds,
            'upload_bytes': self.upload_bytes,
            'download_bytes': self.download_bytes,
            'evaluation_upload_bytes': self.evaluation_upload_bytes,
            'evaluation_download_bytes': self.evaluation_download_bytes,
            'client_peak_bytes': dict(self.client_peak_bytes),
            **self._server_state(),
            **self._selection_state(),
        }

    def load_state_dict(self, state):
        if sorted(state['client_peak_bytes']) != sorted(self.visible_client_ids):
            raise ValueError('efficiency state belongs to a different set of visible clients')
        self.completed_rounds = int(state['completed_rounds'])
        self.upload_bytes = int(state['upload_bytes'])
        self.download_bytes = int(state['download_bytes'])
        # 加入评估传输计数之前保存的 checkpoint 没有这两项，按 0 处理
        self.evaluation_upload_bytes = int(state.get('evaluation_upload_bytes', 0))
        self.evaluation_download_bytes = int(state.get('evaluation_download_bytes', 0))
        self.client_peak_bytes = {int(c): int(v) for c, v in state['client_peak_bytes'].items()}
        self.server_steps = int(state.get('server_steps', 0))
        self.server_seconds = float(state.get('server_seconds', 0.0))
        self.server_peak_cuda_bytes = int(state.get('server_peak_cuda_bytes', 0))
        self.selection_recorded = bool(state.get('selection_recorded', False))
        self.selection_upload_bytes = int(state.get('selection_upload_bytes', 0))
        self.selection_download_bytes = int(state.get('selection_download_bytes', 0))
        self.selection_client_costs = state.get('selection_client_costs', {})
        self.selection_statistics = state.get('selection_statistics')
