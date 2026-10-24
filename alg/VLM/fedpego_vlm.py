"""FedAvg + PEGO-LLaVA, adapted from JudgingH/PEGO's published code."""
import copy

import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavglora_vlm import fedavglora_vlm
from network.VLM.pego_vlm import pego_vlm_penalties


PEGO_PROTOCOL = 'pego_llava_seven_targets_groups_adam_fp32_step_v1'


def pego_config(args):
    return {
        'implementation': PEGO_PROTOCOL,
        'reference': 'JudgingH/PEGO@fb8700b4b92b0db168e1fb56b54d1631026c4f11',
        'frozen': ['CLIP vision encoder', 'all original Mistral parameters'],
        'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                         'gate_proj', 'up_proj', 'down_proj'],
        'lora_layers': 'all Mistral decoder layers',
        'groups': args.pego_groups, 'rank_per_group': args.lora_r,
        'effective_rank_budget': args.pego_groups * args.lora_r,
        'forward': 'W + sum_g(B_g @ A_g), unit scaling, no dropout',
        'initialization': 'independent Kaiming uniform A per group, zero B',
        'projector': 'fully trainable, shared, no PEGO penalty',
        'loss': 'causal answer CE + lambda * (Preserve + Diversify)',
        'preserve': 'sum_projection,group ||W (B_g A_g)^T||_entrywise_L1',
        'diversify': 'sum_projection,g<h ||(B_g A_g)(B_h A_h)^T||_entrywise_L1',
        'lambda': args.pego_lambda, 'normalization': None,
        'penalty_dtype': 'float32', 'penalty_chunk_rows': args.pego_chunk_rows,
        'optimizer': 'torch.optim.Adam', 'lr': args.lr,
        'weight_decay': args.weight_decay,
        'betas': [args.adam_beta1, args.adam_beta2], 'eps': args.adam_epsilon,
        'optimizer_state': 'independent per client, retained across rounds and resume, FP32',
        'precision': 'non-quantized BF16 weights/forward; FP32 Adam update then cast back',
        'scheduler': None, 'warmup_ratio': 0, 'max_grad_norm': None,
        'aggregation': 'each layer/projection/group A and B separately, plus projector; QA-count weighted',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def _float_trainable(parameters):
    dtypes = [p.dtype for p in parameters]
    for p in parameters:
        p.data = p.data.float()
        if p.grad is not None:
            p.grad.data = p.grad.data.float()
    return dtypes


def _restore_dtypes(parameters, dtypes):
    for p, dtype in zip(parameters, dtypes):
        p.data = p.data.to(dtype=dtype)
        if p.grad is not None:
            p.grad.data = p.grad.data.to(dtype=dtype)


def train_pego_vlm(model, loader, optimizer, device, regularization=1e-3, chunk_rows=256):
    """Official summed objective; only the classification loss changes to VQA CE."""
    model.hf_model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    totals = dict(task_loss=0., preserve_loss=0., diversify_loss=0.,
                  weighted_regularization=0., total_loss=0.)
    batches = 0
    for images, questions, answers in loader:
        optimizer.zero_grad(set_to_none=True)
        task = model.forward_loss(images, questions, answers, device)
        preserve, diversify = pego_vlm_penalties(model.hf_model, chunk_rows)
        weighted = regularization * (preserve + diversify)
        loss = task + weighted
        if not torch.isfinite(loss).all():
            raise FloatingPointError('Non-finite PEGO objective; round cannot be aggregated')
        loss.backward()
        # Official PEGO converts weights/gradients to FP32 for Adam, then back
        # to its forward precision. Frozen 7B weights need no conversion.
        dtypes = _float_trainable(parameters)
        try:
            torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
            optimizer.step()
        finally:
            _restore_dtypes(parameters, dtypes)
        for name, value in zip(totals, (task, preserve, diversify, weighted, loss)):
            totals[name] += value.detach().item()
        batches += 1
    if batches == 0:
        raise ValueError('PEGO requires a nonempty local training epoch')
    return {name: value / batches for name, value in totals.items()}


class fedpego_vlm(fedavglora_vlm):
    # Reuse separate-tensor FedAvg, CPU client snapshots and optimizer/RNG
    # checkpointing. PEGO has its own mode, optimizer and training objective.
    TRAINING_STATE_VERSION = PEGO_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'pego'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('PEGO benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        self.client_scheduler_states = [None] * args.n_clients
        self.last_train_components = {}

    def _make_optimizer(self, params):
        return torch.optim.Adam(
            params, lr=self.args.lr, weight_decay=self.args.weight_decay,
            betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon)

    def _load_client_to_gpu(self, cid, gpu_id):
        model = self.gpu_models[gpu_id]
        model.load_trainable_state_dict(self.client_adapters[cid])
        optimizer = self.gpu_optimizers[gpu_id]
        optimizer.zero_grad(set_to_none=True)
        params = [p for p in model.parameters() if p.requires_grad]
        # Optimizer.load_state_dict casts moments to parameter dtype. Temporarily
        # use FP32 here so a resume/client switch cannot round Adam history to BF16.
        dtypes = _float_trainable(params)
        try:
            optimizer.load_state_dict(copy.deepcopy(self.client_opt_states[cid]))
        finally:
            _restore_dtypes(params, dtypes)

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('PEGO requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                components = train_pego_vlm(
                    self.gpu_models[gpu_id], dataloader, self.gpu_optimizers[gpu_id],
                    f'cuda:{gpu_id}', self.args.pego_lambda, self.args.pego_chunk_rows)
                self._save_client_from_gpu(cid, gpu_id)
                self.last_train_components[cid] = components
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return components['total_loss'], 0.
