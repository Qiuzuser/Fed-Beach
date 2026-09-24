"""C2A-LLaVA†: FedAvg a label-free factorized hypernetwork and projector."""
import copy

import torch

from alg.base_vlm import FedVLMBase
from alg.fedavglora_vlm import fedavglora_vlm
from alg.fedpego_vlm import _float_trainable, _restore_dtypes
from util.train_vlm import eval_vlm


C2A_PROTOCOL = 'c2a_llava_no_le_prefix_context_tied_transpose_v1'


def c2a_config(args):
    return {
        'implementation': C2A_PROTOCOL,
        'reference': 'yeachan-kr/c2a@f6c88a6724bded35307108bb2c0868b30c22781f',
        'variant': 'w/o LE, shared hypernetwork after every Mistral FFN, full projector',
        'frozen': ['CLIP', 'all original Mistral parameters'],
        'rank': args.adapter_size, 'task_dim': args.c2a_task_dim, 'con_dim': args.c2a_con_dim,
        'source_difference': 'source con_dim=32, paper=64; use source default',
        'adapter': 'h + GELU(h @ D + b1) @ U + b2; paper ties U=D.T (row-vector convention)',
        'weight_tying_difference': 'correct source view/reshape to transpose as paper Eq.6',
        'hypernetwork': 'row_L2_normalize((hyper_lower @ hyper_higher).view(task_dim,-1) + adapter_bias)',
        'label_embedding': None, 'hospital_id_embedding': None,
        'context': 'image/question prefix only, per-token L2 then masked token mean then batch mean',
        'context_difference': 'image token-pooling order; source normalizes after unmasked token mean; paper batch max',
        'generation': 'batched prefill context, fixed per-layer generated adapters through cached decoding',
        'initialization': 'factors Normal(0,.01); embedding/Linear PyTorch defaults; all adapter biases zero',
        'optimizer': 'torch.optim.AdamW', 'lr': args.lr, 'betas': [.9, .999], 'eps': 1e-8,
        'weight_decay': args.weight_decay, 'decay_groups': 'all trainable parameters including biases',
        'source_reg_flag': 'main.py reg=1e-5 is unused; AdamW actual default decay=.01',
        'optimizer_state': 'recreated per client each round', 'scheduler': None, 'max_grad_norm': None,
        'loss': 'causal answer-token cross entropy',
        'aggregation': 'hypernet factors, embeddings, projections and biases + full projector; QA-count weighted',
        'G_P_U': 'same broadcast hypernet/projector, current input-batch context, no private parameters or calibration',
        'batch_dependence': 'inference depends on unlabeled batch composition; keep fixed eval batch/order',
        'precision': 'non-quantized BF16 base/projector/adapter application; FP32 hypernet masters and AdamW updates',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def train_c2a_vlm(model, loader, optimizer, device):
    model.set_prompt_training_mode()
    model.hf_model.model.mm_projector.train()
    hyper = model.hf_model.model.c2a_hypernet
    hyper.train()
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    total, batches = 0., 0
    try:
        for images, questions, answers in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.forward_loss(images, questions, answers, device)
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Non-finite C2A objective; round cannot be aggregated')
            # Context stays alive through checkpoint recomputation in backward.
            loss.backward()
            dtypes = _float_trainable(parameters)
            try:
                torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
                optimizer.step()
            finally:
                _restore_dtypes(parameters, dtypes)
            total += loss.detach().item()
            batches += 1
            hyper.clear_context()
    finally:
        optimizer.zero_grad(set_to_none=True)
        hyper.clear_context()
    if not batches:
        raise ValueError('C2A requires a nonempty complete local epoch')
    return total / batches, 0.


class c2a_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = C2A_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'c2a'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('C2A benchmark requires one complete local epoch')
        FedVLMBase.__init__(self, args)
        for model in self.gpu_models.values():
            expected = {n for n, p in model.named_parameters() if self._is_shared_key(n)}
            if not expected or {n for n, p in model.named_parameters() if p.requires_grad} != expected:
                raise ValueError('C2A must train only the shared hypernetwork and complete projector')
        self.client_scheduler_states = [None] * args.n_clients
        self.completed_rounds, self.client_round = 0, [-1] * args.n_clients

    @staticmethod
    def _is_shared_key(key):
        return '.c2a_hypernet.' in key or 'mm_projector' in key

    def _make_optimizer(self, params):
        # Source passes only lr to torch.optim.AdamW: keep its actual defaults,
        # including bias weight decay, not the unused CLI --reg argument.
        return torch.optim.AdamW(params, lr=self.args.lr, weight_decay=self.args.weight_decay,
                                 betas=(.9, .999), eps=1e-8)

    def _load_client_to_gpu(self, cid, gpu_id):
        self.gpu_models[gpu_id].load_trainable_state_dict(self.client_adapters[cid])

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('C2A requires a nonempty complete local epoch')
        if round_idx != self.completed_rounds or self.client_round[cid] == round_idx:
            raise ValueError('C2A requires exactly one client epoch per communication round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                model = self.gpu_models[gpu_id]
                optimizer = self._make_optimizer([p for p in model.parameters() if p.requires_grad])
                self.gpu_optimizers[gpu_id] = optimizer
                result = train_c2a_vlm(model, dataloader, optimizer, f'cuda:{gpu_id}')
                self._save_client_from_gpu(cid, gpu_id)
                self.client_round[cid] = round_idx
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return result

    def server_aggre(self):
        if any(r != self.completed_rounds for r in self.client_round):
            raise RuntimeError('All visible C2A clients must finish before aggregation')
        if any(not self._is_shared_key(key) for key in self.server_adapter):
            raise ValueError('C2A must communicate hypernetwork/projector, not generated adapter weights')
        super().server_aggre()
        self.completed_rounds += 1

    def _evaluate(self, state, dataloader, gpu_id, max_samples):
        with self.gpu_locks[gpu_id]:
            model = self.gpu_models[gpu_id]
            model.load_trainable_state_dict(state)
            try:
                return eval_vlm(model, dataloader, f'cuda:{gpu_id}',
                                max_new_tokens=self.args.max_new_tokens, max_samples=max_samples)
            finally:
                model.hf_model.model.c2a_hypernet.clear_context()

    def server_eval(self, dataloader, max_samples=None):
        return self._evaluate(self.server_adapter, dataloader, 0, max_samples)

    def client_eval(self, cid, dataloader, max_samples=None):
        return self._evaluate(self.client_adapters[cid], dataloader, cid % self.n_gpus, max_samples)

    def load_client_adapter(self, cid, state):
        expected = self.server_adapter
        if state.keys() != expected.keys() or any(state[k].shape != v.shape for k, v in expected.items()):
            raise ValueError('Incompatible C2A client state')
        super().load_client_adapter(cid, state)

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, client_round=list(self.client_round))
        return state

    def validate_training_state(self, state):
        super().validate_training_state(state)
        count = state.get('completed_rounds')
        if (not isinstance(count, int) or not 0 <= count <= self.args.iters
                or state.get('client_round') != [count - 1] * self.args.n_clients
                or any(s is not None for s in state['schedulers'])):
            raise ValueError('Inconsistent C2A round/scheduler state')

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        self.completed_rounds = state['completed_rounds']
        self.client_round = copy.deepcopy(state['client_round'])
