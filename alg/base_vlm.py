"""
Base class for VLM federated algorithms — parallel client training.

设计：
  - 每张 GPU 加载一份完整模型（LoRA 方法约 16.5GB/GPU）
  - ThreadPoolExecutor 并发训练客户端（max_workers = n_gpus）
  - GPU 锁保证同一张卡不同时被两个客户端占用
  - 客户端 adapter state 以 CPU tensor 形式存储（极小，~50MB/client）

GPU 分配（4 卡，6 客户端）:
  - 线程池 worker 数 = n_gpus = 4
  - 客户端 → GPU 轮询分配 (cid % n_gpus)
  - 同卡多客户端时由 GPU 锁串行，跨卡同时并行
  - 实际并行度: 4-way，总时间 ≈ 2 × 单客户端训练时间
"""

import copy
import threading
import concurrent.futures

import torch
import torch.nn as nn
import torch.optim as optim

from util.train_vlm import train_vlm, eval_vlm


class FedVLMBase(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        n_physical = torch.cuda.device_count()
        if n_physical == 0:
            raise RuntimeError('No CUDA GPU found. VLM training requires GPU.')

        mode = getattr(args, 'vlm_mode', 'lora')

        # Full-FT 用 device_map='auto' 跨所有 GPU，只需 1 份模型副本；
        # LoRA 方法每张 GPU 一份副本，实现真并行。
        self.n_gpus = 1 if mode == 'fullft' else n_physical

        # ── 加载模型副本 ─────────────────────────────────────────
        from network.llava_med import build_llava_med
        self.gpu_models = {}
        for gpu_id in range(self.n_gpus):
            print(f'[VLM] Loading model replica {gpu_id} …')
            m = build_llava_med(args, device=f'cuda:{gpu_id}')
            self.gpu_models[gpu_id] = m
        print(f'[VLM] {self.n_gpus} model replica(s) loaded.')

        # Ensure all replicas share identical randomly-initialised trainable params.
        # Critical for FFA-LoRA (lora_A frozen, never aggregated) and PromptFL
        # (prompt_embeddings randomly initialised). Without this, clients on
        # different GPUs start from different points.
        if self.n_gpus > 1:
            ref = {k: v.detach().clone()
                   for k, v in self.gpu_models[0].named_parameters()
                   if v.requires_grad}
            for gid in range(1, self.n_gpus):
                with torch.no_grad():
                    for name, param in self.gpu_models[gid].named_parameters():
                        if name in ref:
                            param.copy_(ref[name].to(param.device))

        tr, tot = self.gpu_models[0].count_trainable_params()
        print(f'[VLM] Trainable: {tr/1e6:.2f}M / {tot/1e6:.2f}M ({100*tr/tot:.2f}%)')

        # ── 每客户端 adapter state（CPU 存储）────────────────────
        init_state = self.gpu_models[0].trainable_state_dict()
        n = args.n_clients
        self.client_adapters = [copy.deepcopy(init_state) for _ in range(n)]
        self.server_adapter  = copy.deepcopy(init_state)

        # ── 每 GPU 独立优化器 ────────────────────────────────────
        lr = getattr(args, 'lr', 2e-4)
        wd = getattr(args, 'weight_decay', 0.0)
        # zeroshot 没有可训练参数，跳过优化器创建（AdamW 空列表会报错）
        # full-FT / surgical-FT 用 8-bit Adam（bitsandbytes）把优化器显存减半
        if mode in ('fullft', 'surgical'):
            import bitsandbytes as bnb
            _make_opt = lambda ps: bnb.optim.AdamW8bit(ps, lr=lr, weight_decay=wd)
        else:
            _make_opt = lambda ps: optim.AdamW(ps, lr=lr, weight_decay=wd)
        self.gpu_optimizers = {}
        for gpu_id, m in self.gpu_models.items():
            # Use m.parameters() (not m.hf_model.parameters()) so that
            # module-level params like prompt_embeddings are included.
            trainable = [p for p in m.parameters() if p.requires_grad]
            if trainable:
                self.gpu_optimizers[gpu_id] = _make_opt(trainable)
        # 每客户端保存 optimizer state，换客户端时恢复
        if self.gpu_optimizers:
            init_opt = self.gpu_optimizers[0].state_dict()
            self.client_opt_states = [copy.deepcopy(init_opt) for _ in range(n)]
        else:
            self.client_opt_states = [None for _ in range(n)]

        # ── GPU 锁（同卡串行，跨卡并行）─────────────────────────
        self.gpu_locks = {gpu_id: threading.Lock() for gpu_id in range(self.n_gpus)}

    # ── 内部：加载 / 保存客户端状态 ─────────────────────────────

    @staticmethod
    def _opt_state_to(state_dict, device):
        """把优化器状态里的张量搬到 device（非张量原样保留）。

        关键：原来用 copy.deepcopy(opt.state_dict()) 会把 ~14.5GB 的优化器状态
        留在 GPU 上，每个客户端一份 → 6 客户端全量微调直接 OOM。搬到 CPU 存储即可。
        """
        out = {'param_groups': state_dict.get('param_groups', []), 'state': {}}
        for k, v in state_dict.get('state', {}).items():
            out['state'][k] = {kk: (vv.to(device) if torch.is_tensor(vv) else vv)
                               for kk, vv in v.items()}
        return out

    def _load_client_to_gpu(self, cid: int, gpu_id: int):
        model = self.gpu_models[gpu_id]
        opt   = self.gpu_optimizers.get(gpu_id)
        model.load_trainable_state_dict(self.client_adapters[cid])
        # 恢复 optimizer state（首轮 state 为空，跳过；从 CPU 搬回 GPU）
        opt_sd = self.client_opt_states[cid]
        if opt is not None and opt_sd and opt_sd.get('state'):
            try:
                opt.load_state_dict(self._opt_state_to(opt_sd, f'cuda:{gpu_id}'))
            except Exception:
                pass   # 参数结构变化时重置

    def _save_client_from_gpu(self, cid: int, gpu_id: int):
        model = self.gpu_models[gpu_id]
        opt   = self.gpu_optimizers.get(gpu_id)
        self.client_adapters[cid]  = model.trainable_state_dict()
        # 关键：优化器状态搬到 CPU 存储，避免每客户端 14.5GB 堆在 GPU → OOM
        if opt is not None:
            self.client_opt_states[cid] = self._opt_state_to(opt.state_dict(), 'cpu')

    # ── FL 接口 ─────────────────────────────────────────────────

    def client_train(self, cid: int, dataloader, round_idx: int, gpu_id: int = None,
                     local_steps: int = None):
        """在指定 GPU 上训练客户端 cid（带 GPU 锁，线程安全）。

        local_steps: 本轮本地训练的 mini-batch 步数（None = 整个 epoch）。
        """
        if gpu_id is None:
            gpu_id = cid % self.n_gpus
        device = f'cuda:{gpu_id}'

        with self.gpu_locks[gpu_id]:
            self._load_client_to_gpu(cid, gpu_id)
            loss, acc = train_vlm(
                self.gpu_models[gpu_id], dataloader,
                self.gpu_optimizers[gpu_id], device,
                max_steps=local_steps,
            )
            self._save_client_from_gpu(cid, gpu_id)

        return loss, acc

    def server_aggre(self):
        raise NotImplementedError

    def client_eval(self, cid: int, dataloader, max_samples: int = None):
        gpu_id = cid % self.n_gpus
        with self.gpu_locks[gpu_id]:
            self.gpu_models[gpu_id].load_trainable_state_dict(
                self.client_adapters[cid])
            return eval_vlm(self.gpu_models[gpu_id], dataloader,
                            f'cuda:{gpu_id}', max_samples=max_samples)

    def server_eval(self, dataloader, max_samples: int = None):
        # 服务器用 GPU 0 评估
        with self.gpu_locks[0]:
            self.gpu_models[0].load_trainable_state_dict(self.server_adapter)
            return eval_vlm(self.gpu_models[0], dataloader, 'cuda:0',
                            max_samples=max_samples)

    # ── checkpoint helpers ───────────────────────────────────────

    def server_adapter_state(self):
        return copy.deepcopy(self.server_adapter)

    def client_adapter_state(self, cid: int):
        return copy.deepcopy(self.client_adapters[cid])

    def load_server_adapter(self, state: dict):
        self.server_adapter = copy.deepcopy(state)
        # 同步到所有 GPU 模型
        for gpu_id, m in self.gpu_models.items():
            m.load_trainable_state_dict(state)

    def load_client_adapter(self, cid: int, state: dict):
        self.client_adapters[cid] = copy.deepcopy(state)

    @property
    def client_weight(self):
        n = self.args.n_clients
        return [1.0 / n] * n
