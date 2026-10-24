"""FedAvg over full CLIP vision + projector + Mistral parameters.

Uses the CoVFT repository's full-FT baseline recipe, adapted to local VQA
training. This is not the CoVFT CVE/CoMoE algorithm. See docs/VLM_FedAvg.md.
"""

import math
import torch
from alg.VLM.base_vlm import FedVLMBase
from util.vlm.training import train_vlm


FULLFT_PROTOCOL = 'clip_projector_mistral_fullft_v1'


def fullft_config(args):
    """Auditable recipe; also prevents resuming the former frozen-CLIP run."""
    return {
        'implementation': FULLFT_PROTOCOL,
        'trainable_scope': ['CLIP vision encoder', 'projector', 'full Mistral LLM'],
        'weight_dtype': 'bfloat16',
        'model_quantization': None,
        'optimizer': 'torch.optim.AdamW',
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'betas': [args.adam_beta1, args.adam_beta2],
        'eps': args.adam_epsilon,
        'max_grad_norm': 1.0,
        'scheduler': 'cosine',
        'warmup_ratio': args.warmup_ratio,
        'schedule_rounds': args.iters,
        'schedule_unit': 'per-client cumulative local optimizer steps',
        'optimizer_state': 'reset at every client communication round',
        'aggregation': 'local training sample count weighted FedAvg',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
        'reference': 'https://github.com/weeknan/CoVFT/blob/main/scripts/v1_5/finetune_fullft_vfm.sh',
    }


def _cosine_warmup_scale(step, total_steps, warmup_steps):
    """HF cosine schedule, indexed by each client's cumulative local updates."""
    if step < warmup_steps:
        return float(step) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


class fedavg_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'fullft'
        # Validate before loading the 7B model. Only local training examples
        # determine FedAvg weights, never validation or unseen VQA-RAD.
        self._sample_weights(args)
        if getattr(args, 'local_epochs', 1) != 1:
            raise ValueError('Full-FT benchmark requires one local epoch')
        super().__init__(args)

    @staticmethod
    def _sample_weights(args):
        counts = getattr(args, 'train_sample_counts', None)
        if (counts is None or len(counts) != args.n_clients
                or any(not math.isfinite(n) or n <= 0 for n in counts)):
            raise ValueError('FedAvg requires positive train_sample_counts for every client')
        total = sum(counts)
        return [n / total for n in counts]

    @property
    def client_weight(self):
        return self._sample_weights(self.args)

    def _make_optimizer(self, params):
        return torch.optim.AdamW(
            params, lr=self.args.lr, weight_decay=self.args.weight_decay,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )

    def _load_client_to_gpu(self, cid, gpu_id):
        self.gpu_models[gpu_id].load_trainable_state_dict(self.client_adapters[cid])
        opt = self.gpu_optimizers[gpu_id]
        # Fresh local AdamW at each client/round. In particular, the next
        # client's first round must never inherit the previous client's moments.
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        for group in opt.param_groups:
            group['lr'] = group['initial_lr'] = self.args.lr

    def _save_client_from_gpu(self, cid, gpu_id):
        self.client_adapters[cid] = self.gpu_models[gpu_id].trainable_state_dict()
        # The declared per-round reset policy needs no optimizer checkpoint.
        self.client_opt_states[cid] = None
        opt = self.gpu_optimizers[gpu_id]
        opt.zero_grad(set_to_none=True)
        opt.state.clear()

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None:
            raise ValueError('Full-FT benchmark uses a complete local epoch, not a step cap')
        if len(dataloader) == 0:
            raise ValueError(f'Client {cid} has no training batches')
        gpu_id = 0 if gpu_id is None else gpu_id
        steps_per_round = len(dataloader)
        total_steps = self.args.iters * steps_per_round
        warmup_steps = math.ceil(self.args.warmup_ratio * total_steps)
        offset = round_idx * steps_per_round
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                optimizer = self.gpu_optimizers[gpu_id]
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lambda step: _cosine_warmup_scale(
                        offset + step, total_steps, warmup_steps),
                )
                loss, acc = train_vlm(
                    self.gpu_models[gpu_id], dataloader, optimizer, f'cuda:{gpu_id}',
                    scheduler=scheduler, error_if_nonfinite=True,
                )
                self._save_client_from_gpu(cid, gpu_id)
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return loss, acc

    def server_aggre(self):
        """FedAvg: weighted average of all trainable params."""
        weights = self.client_weight
        keys = self.server_adapter.keys()
        for state in self.client_adapters:
            if state.keys() != keys:
                raise ValueError('Full-FT client/server parameter sets differ')
        agg = {}
        for key in keys:
            agg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                value = self.client_adapters[cid][key]
                if value.shape != agg[key].shape:
                    raise ValueError(f'Full-FT client {cid} shape mismatch: {key}')
                agg[key].add_(value.float(), alpha=w)
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg
        # All clients receive the same read-only snapshot. Local training
        # copies it into the model, then replaces its own CPU snapshot.
        for cid in range(self.args.n_clients):
            self.client_adapters[cid] = dict(agg)

    def server_adapter_state(self):
        return dict(self.server_adapter)

    def client_adapter_state(self, cid):
        return dict(self.client_adapters[cid])

    def _memory_devices(self, gpu_id):
        # build_llava_med places the full model on GPU 0, not device_map='auto'.
        return [gpu_id]
