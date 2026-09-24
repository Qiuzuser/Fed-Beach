"""FedSA-LoRA-LLaVA adaptation: shared A/projector, private B.

Official FedSA LLM recipe (SGD, r=8, alpha=16, dropout=.05), extended to
seven Mistral projections and a fully trainable projector. For G/U only,
upload and arithmetically average visible clients' B, without broadcasting B.
"""

import copy
import math
import random
import numpy as np
import torch
from alg.base_vlm import FedVLMBase
from util.train_vlm import train_vlm


FEDSA_PROTOCOL = 'fedsalora_llava_seven_targets_sgd_arithmetic_b_v1'


def fedsa_config(args):
    return {
        'implementation': FEDSA_PROTOCOL,
        'reference': 'FedSA-LoRA@5e616a06e806a8804e09820ddebfcbd2363f0a2f',
        'source_config': 'federatedscope/llm/yamls/fedsa-lora.yaml',
        'adaptation': 'FedSA-LoRA-LLaVA: seven projections, full projector, mean B for G/U',
        'frozen': ['CLIP vision encoder', 'original Mistral parameters'],
        'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                         'gate_proj', 'up_proj', 'down_proj'],
        'lora_layers': 'all Mistral decoder layers',
        'r': args.lora_r, 'alpha': args.lora_alpha,
        'scaling': 'alpha/r', 'dropout': args.lora_dropout,
        'initialization': 'Kaiming uniform A, zero B (PEFT default)',
        'projector': 'fully trained and shared, same SGD learning rate as LoRA',
        'optimizer': 'torch.optim.SGD', 'lr': args.lr,
        'momentum': 0.0, 'weight_decay': args.weight_decay, 'nesterov': False,
        'optimizer_state': 'new optimizer per client communication round',
        'scheduler': None, 'warmup_ratio': 0, 'max_grad_norm': None,
        'loss': 'causal cross entropy on answer tokens',
        'weight_dtype': 'bfloat16', 'model_quantization': None,
        'aggregation': 'A and projector weighted by visible training QA counts',
        'global_B': 'arithmetic mean of all visible client B, evaluation only',
        'B_communication': 'one upload per client per evaluation event, never broadcast',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


class fedsalora_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'fedsalora'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('FedSA-LoRA benchmark requires one local epoch')
        super().__init__(args)
        self._global_eval_ready = False

    @staticmethod
    def _sample_weights(args):
        counts = getattr(args, 'train_sample_counts', None)
        if (counts is None or len(counts) != args.n_clients
                or any(not math.isfinite(n) or n <= 0 for n in counts)):
            raise ValueError('FedSA-LoRA requires positive training counts for all visible clients')
        return [n / sum(counts) for n in counts]

    @property
    def client_weight(self):
        return self._sample_weights(self.args)

    def _make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.args.lr, momentum=0.0,
                               weight_decay=self.args.weight_decay, nesterov=False)

    def _load_client_to_gpu(self, cid, gpu_id):
        model = self.gpu_models[gpu_id]
        model.load_trainable_state_dict(self.client_adapters[cid])
        # The official trainer rebuilds SGD at each local training routine.
        self.gpu_optimizers[gpu_id] = self._make_optimizer(
            [p for p in model.parameters() if p.requires_grad])

    def _save_client_from_gpu(self, cid, gpu_id):
        self.client_adapters[cid] = self.gpu_models[gpu_id].trainable_state_dict()
        self.client_opt_states[cid] = None  # SGD without momentum has no history.
        self.gpu_optimizers[gpu_id].zero_grad(set_to_none=True)

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('FedSA-LoRA requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        self._global_eval_ready = False
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                loss, acc = train_vlm(
                    self.gpu_models[gpu_id], dataloader, self.gpu_optimizers[gpu_id],
                    f'cuda:{gpu_id}', max_grad_norm=float('inf'), error_if_nonfinite=True)
                self._save_client_from_gpu(cid, gpu_id)
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return loss, acc

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        private = self._state_numel({k: v for k, v in state.items()
                                     if 'lora_B' in k})
        return self._state_numel(state) - private, private

    def communication_download_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.server_adapter.items()
                                  if 'lora_B' not in k})

    def communication_upload_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.client_adapters[cid].items()
                                  if 'lora_B' not in k})

    def server_aggre(self):
        weights = self.client_weight
        self._validate_client_states()

        # Aggregate lora_A + connector (everything except lora_B).
        agg = {}
        for key in self.client_adapters[0]:
            if 'lora_B' in key:
                continue
            agg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter.update(agg)
        self._global_eval_ready = False

        # Broadcast only lora_A + connector; preserve each client's own lora_B.
        for cid in range(self.args.n_clients):
            for key, val in agg.items():
                self.client_adapters[cid][key] = copy.deepcopy(val)

    def prepare_global_evaluation(self):
        """Upload B once per evaluation event, never during training exchange."""
        self._validate_client_states()
        n_visible = self.args.n_clients  # VQA-RAD is a separate loader, never a client state.
        lora_b_avg = {}
        for key in self.client_adapters[0]:
            if 'lora_B' in key:
                lora_b_avg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
                for state in self.client_adapters:
                    lora_b_avg[key].add_(state[key].float(), alpha=1.0 / n_visible)
                lora_b_avg[key] = lora_b_avg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter.update(lora_b_avg)
        uploaded = sum(self._state_bytes({k: v for k, v in state.items()
                                         if 'lora_B' in k})
                       for state in self.client_adapters)
        with self._efficiency_lock:
            self._upload_bytes += uploaded
            self._evaluation_upload_bytes = (
                getattr(self, '_evaluation_upload_bytes', 0) + uploaded)
        self._global_eval_ready = True

    def server_eval(self, dataloader, max_samples=None):
        # Also covers direct/final server evaluation outside evalandprint_vlm.
        if not getattr(self, '_global_eval_ready', False):
            self.prepare_global_evaluation()
        return super().server_eval(dataloader, max_samples=max_samples)

    def _validate_state(self, state):
        if state.keys() != self.server_adapter.keys():
            raise ValueError('FedSA-LoRA client/server parameter sets differ')
        for key, value in state.items():
            if value.shape != self.server_adapter[key].shape:
                raise ValueError(f'FedSA-LoRA parameter shape mismatch: {key}')

    def _validate_client_states(self):
        self._sample_weights(self.args)
        if len(self.client_adapters) != self.args.n_clients:
            raise ValueError('FedSA-LoRA must contain only the visible training clients')
        keys = self.server_adapter.keys()
        if (not any('lora_A' in k for k in keys) or not any('lora_B' in k for k in keys)
                or any(not any(tag in k for tag in ('lora_A', 'lora_B', 'mm_projector'))
                       for k in keys)):
            raise ValueError('FedSA-LoRA state must contain LoRA A/B and optional projector only')
        for state in self.client_adapters:
            self._validate_state(state)

    def load_server_adapter(self, state):
        super().load_server_adapter(state)
        self._global_eval_ready = False

    def load_client_adapter(self, cid, state):
        self._validate_state(state)
        super().load_client_adapter(cid, state)
        self._global_eval_ready = False

    def training_state_dict(self):
        return {
            'version': FEDSA_PROTOCOL,
            'global_eval_ready': self._global_eval_ready,
            'rng': {
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
                'numpy': np.random.get_state(), 'python': random.getstate(),
            },
        }

    def validate_training_state(self, state):
        if (not state or state.get('version') != FEDSA_PROTOCOL
                or not isinstance(state.get('global_eval_ready'), bool)
                or not {'torch', 'cuda', 'numpy', 'python'} <= state.get('rng', {}).keys()):
            raise ValueError('Missing/incompatible FedSA-LoRA training state')
        if state['rng']['cuda'] and len(state['rng']['cuda']) != torch.cuda.device_count():
            raise ValueError('FedSA-LoRA resume requires the same visible GPU count')

    def load_training_state_dict(self, state):
        self.validate_training_state(state)
        self._validate_client_states()
        self._global_eval_ready = state['global_eval_ready']
        rng = state['rng']
        torch.set_rng_state(rng['torch'])
        if rng['cuda']:
            torch.cuda.set_rng_state_all(rng['cuda'])
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
