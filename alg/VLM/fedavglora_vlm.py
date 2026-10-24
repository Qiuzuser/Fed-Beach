"""FedAvg of Mistral LoRA A/B and the full projector; CLIP stays frozen.

The requested CLIP-LoRA optimization recipe is adapted to causal VQA, not
claimed as the LLaVA instruction-tuning recipe. See docs/VLM_FedAvg_LoRA.md.
"""

import copy
import math
import random
import numpy as np
import torch
from alg.VLM.base_vlm import FedVLMBase
from util.vlm.training import train_vlm


FEDLORA_PROTOCOL = 'mistral_seven_projections_clip_lora_recipe_v1'


def fedlora_config(args):
    return {
        'implementation': FEDLORA_PROTOCOL,
        'reference': 'CLIP-LoRA@ce3701ba370576f082e1295fbd90760961ead724',
        'adaptation': 'CLIP-LoRA recipe transferred to federated LLaVA-Med VQA',
        'frozen': ['CLIP vision encoder', 'original Mistral parameters'],
        'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                         'gate_proj', 'up_proj', 'down_proj'],
        'lora_layers': 'all Mistral decoder layers',
        'projector': 'full training, same optimizer and learning rate as LoRA',
        'r': args.lora_r, 'alpha': args.lora_alpha,
        'scaling': 'alpha/sqrt(r)', 'dropout': args.lora_dropout,
        'initialization': 'Kaiming uniform A, zero B',
        'weight_dtype': 'bfloat16', 'model_quantization': None,
        'loss': 'causal cross entropy on answer tokens',
        'optimizer': 'torch.optim.AdamW', 'lr': args.lr,
        'weight_decay': args.weight_decay,
        'betas': [args.adam_beta1, args.adam_beta2], 'eps': args.adam_epsilon,
        'max_grad_norm': None,
        'scheduler': 'CosineAnnealingLR', 'eta_min': args.lora_eta_min,
        'warmup_ratio': 0, 'schedule_rounds': args.iters,
        'schedule_unit': 'per-client cumulative optimizer updates',
        'optimizer_state': 'private to each client, retained across rounds and resume',
        'aggregation': 'separate A, B, projector tensors weighted by training QA count',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def _cpu_snapshot(value):
    """Detach state from a reusable GPU optimizer, also when testing on CPU."""
    if torch.is_tensor(value):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict):
        return {k: _cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(v) for v in value)
    return copy.deepcopy(value)


class fedavglora_vlm(FedVLMBase):
    TRAINING_STATE_VERSION = FEDLORA_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'fedavglora'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('FedAvg+LoRA benchmark requires one local epoch')
        super().__init__(args)
        self.client_scheduler_states = [None] * args.n_clients

    @staticmethod
    def _sample_weights(args):
        counts = getattr(args, 'train_sample_counts', None)
        if (counts is None or len(counts) != args.n_clients
                or any(not math.isfinite(n) or n <= 0 for n in counts)):
            raise ValueError('FedAvg+LoRA requires positive training counts for every client')
        return [n / sum(counts) for n in counts]

    @property
    def client_weight(self):
        return self._sample_weights(self.args)

    def _make_optimizer(self, params):
        return torch.optim.AdamW(
            params, lr=self.args.lr, weight_decay=self.args.weight_decay,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon)

    def _load_client_to_gpu(self, cid, gpu_id):
        self.gpu_models[gpu_id].load_trainable_state_dict(self.client_adapters[cid])
        optimizer = self.gpu_optimizers[gpu_id]
        optimizer.zero_grad(set_to_none=True)
        # Loading an EMPTY state is necessary: the preceding client may have
        # used this GPU. Never skip it or silently swallow an incompatible state.
        optimizer.load_state_dict(copy.deepcopy(self.client_opt_states[cid]))

    def _save_client_from_gpu(self, cid, gpu_id):
        self.client_adapters[cid] = self.gpu_models[gpu_id].trainable_state_dict()
        optimizer = self.gpu_optimizers[gpu_id]
        self.client_opt_states[cid] = _cpu_snapshot(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()

    def _client_scheduler(self, cid, optimizer, steps_per_round, round_idx):
        total = self.args.iters * steps_per_round
        state = self.client_scheduler_states[cid]
        if state is None:
            if round_idx != 0:
                raise ValueError('Missing client scheduler state; cannot restart cosine mid-run')
        elif state['T_max'] != total or state['last_epoch'] != round_idx * steps_per_round:
            raise ValueError('Client data length or scheduler progress changed during resume')
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total, eta_min=self.args.lora_eta_min)
        if state is not None:
            scheduler.load_state_dict(copy.deepcopy(state))
        return scheduler

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('FedAvg+LoRA requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                optimizer = self.gpu_optimizers[gpu_id]
                scheduler = self._client_scheduler(cid, optimizer, len(dataloader), round_idx)
                loss, acc = train_vlm(
                    self.gpu_models[gpu_id], dataloader, optimizer, f'cuda:{gpu_id}',
                    # Source recipe has no clipping. Infinity preserves finite
                    # gradients while retaining the nonfinite-gradient check.
                    max_grad_norm=float('inf'), scheduler=scheduler,
                    error_if_nonfinite=True)
                self._save_client_from_gpu(cid, gpu_id)
                self.client_scheduler_states[cid] = copy.deepcopy(scheduler.state_dict())
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return loss, acc

    def server_aggre(self):
        """FedAvg over all trainable params (lora_A + lora_B + connector)."""
        weights = self.client_weight
        if len(self.client_adapters) != len(weights):
            raise ValueError('FedAvg+LoRA client count mismatch')
        keys = self.server_adapter.keys()
        if any(state.keys() != keys for state in self.client_adapters):
            raise ValueError('FedAvg+LoRA client/server parameter sets differ')
        agg = {}
        for key in keys:
            agg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                value = self.client_adapters[cid][key]
                if value.shape != agg[key].shape:
                    raise ValueError(f'Client {cid} parameter shape mismatch: {key}')
                agg[key].add_(value.float(), alpha=w)
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg
        for cid in range(self.args.n_clients):
            self.client_adapters[cid] = copy.deepcopy(agg)

    def training_state_dict(self):
        return {
            'version': self.TRAINING_STATE_VERSION,
            'optimizers': _cpu_snapshot(self.client_opt_states),
            'schedulers': copy.deepcopy(self.client_scheduler_states),
            'rng': {
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
                'numpy': np.random.get_state(), 'python': random.getstate(),
            },
        }

    def validate_training_state(self, state):
        if (not state or state.get('version') != self.TRAINING_STATE_VERSION
                or len(state.get('optimizers', [])) != self.args.n_clients
                or len(state.get('schedulers', [])) != self.args.n_clients
                or not {'torch', 'cuda', 'numpy', 'python'} <= state.get('rng', {}).keys()):
            raise ValueError('Missing/incompatible FedAvg+LoRA optimizer/scheduler/RNG checkpoint')
        for optimizer, scheduler in zip(state['optimizers'], state['schedulers']):
            if not isinstance(optimizer, dict) or not {'state', 'param_groups'} <= optimizer.keys():
                raise ValueError('Invalid FedAvg+LoRA client optimizer checkpoint')
            if scheduler is not None and not {'T_max', 'last_epoch', 'base_lrs'} <= scheduler.keys():
                raise ValueError('Invalid FedAvg+LoRA client scheduler checkpoint')
        cuda_states = state['rng']['cuda']
        if cuda_states and len(cuda_states) != torch.cuda.device_count():
            raise ValueError('FedAvg+LoRA resume requires the same visible GPU count')

    def load_training_state_dict(self, state):
        self.validate_training_state(state)
        self.client_opt_states = _cpu_snapshot(state['optimizers'])
        self.client_scheduler_states = copy.deepcopy(state['schedulers'])
        rng = state['rng']
        torch.set_rng_state(rng['torch'])
        if rng['cuda']:
            torch.cuda.set_rng_state_all(rng['cuda'])
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
