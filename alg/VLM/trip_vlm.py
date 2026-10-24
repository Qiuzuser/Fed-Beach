"""TRIP-LLaVA†: FedAvg input prompt experts and parameter-free CLIP routing."""
import copy

import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavglora_vlm import fedavglora_vlm


TRIP_PROTOCOL = 'trip_llava_frozen_post_image_reverse_kl_v1'
EXPERT_KEY = 'trip_prompt.experts'


def trip_config(args):
    return {
        'implementation': TRIP_PROTOCOL,
        'reference': 'TRIP@7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc',
        'source_config': 'train.sh + methods/FedMoeP_NR_cos.py',
        'frozen': ['CLIP vision encoder', 'complete mm_projector', 'all original Mistral parameters'],
        'trainable': 'input prompt expert bank only; no trainable router or private parameters',
        'total_prompt_budget': args.n_prompt, 'experts': args.trip_experts,
        'tokens_per_expert': args.n_prompt // args.trip_experts,
        'initialization': 'independent Normal(0,0.02) experts; shared fixed orthogonal FP32 keys',
        'placement': 'weighted sum of experts immediately after projected image tokens',
        'router_tokens': 'final CLIP encoder output including CLS, before pool norm/projection',
        'router': 'capacity-constrained clustering + cosine-cost Hungarian bijection',
        'capacity_train': args.trip_capacity_train, 'capacity_infer': args.trip_capacity_infer,
        'cluster_iters': args.trip_cluster_iters, 'cluster_eta': 1e-4, 'cluster_tol': 1e-4,
        'route_seed': args.seed, 'route_cache_size': args.trip_cache_size,
        'cpu_threads_max': args.trip_cpu_threads,
        'optimizer': 'torch.optim.AdamW', 'lr': args.lr, 'betas': [.9, .98],
        'eps': 1e-7, 'weight_decay': args.weight_decay,
        'optimizer_state': 'recreated for every client at the start of every round',
        'scheduler': 'lr * gamma ** round_index (0-based)', 'gamma': args.trip_gamma,
        'warmup': None, 'max_grad_norm': None,
        'anchor_coefficient': args.trip_anchor, 'temperature': 1.,
        'loss': 'answer CE + lambda * KL(prompt || frozen base), mean over supervised answer tokens',
        'loss_adaptation': 'reverse KL from user images; source CLIP uses teacher-to-student soft CE',
        'teacher': 'same frozen no-prompt LLaVA on image/question and causal gold answer prefixes',
        'loss_chunk_tokens': args.trip_loss_chunk_tokens,
        'aggregation': 'each corresponding expert weighted by visible training QA counts',
        'evaluation': 'broadcast FedAvg expert bank for G/P/U; no private experts or Beta/EMA branch',
        'precision': 'non-quantized BF16 base; FP32 expert masters, AdamW states, routing and KL',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def train_trip_vlm(model, loader, optimizer, device, coefficient=1., chunk_tokens=128):
    model.set_prompt_training_mode()
    model.trip_prompt.train()
    totals = dict(task_loss=0., anchor_loss=0., weighted_regularization=0., total_loss=0.)
    batches = 0
    for images, questions, answers in loader:
        optimizer.zero_grad(set_to_none=True)
        parts = model.forward_trip_objective(images, questions, answers, device, coefficient, chunk_tokens)
        if not torch.isfinite(parts['total_loss']).all():
            raise FloatingPointError('Non-finite TRIP objective; round cannot be aggregated')
        parts['total_loss'].backward()
        torch.nn.utils.clip_grad_norm_([model.trip_prompt.experts], float('inf'), error_if_nonfinite=True)
        optimizer.step()
        for key in totals:
            totals[key] += parts[key].detach().item()
        batches += 1
    if not batches:
        raise ValueError('TRIP requires a nonempty complete local epoch')
    return {key: value / batches for key, value in totals.items()}


class trip_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = TRIP_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'trip'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('TRIP benchmark requires one local epoch')
        torch.set_num_threads(min(torch.get_num_threads(), args.trip_cpu_threads))
        FedVLMBase.__init__(self, args)
        for model in self.gpu_models.values():
            if {n for n, p in model.named_parameters() if p.requires_grad} != {EXPERT_KEY}:
                raise ValueError('TRIP must train only the input prompt expert bank')
        self.client_scheduler_states = [None] * args.n_clients
        self.completed_rounds = 0
        self.client_round = [-1] * args.n_clients
        self.last_train_components = {}
        self.router_state_dict()  # Every replica must share the same expert identities.

    def _make_optimizer(self, params):
        return torch.optim.AdamW(params, lr=self.args.lr, betas=(.9, .98), eps=1e-7,
                                 weight_decay=self.args.weight_decay)

    def _load_client_to_gpu(self, cid, gpu_id):
        self.gpu_models[gpu_id].load_trainable_state_dict(self.client_adapters[cid])

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('TRIP requires a nonempty complete local epoch')
        if round_idx != self.completed_rounds or self.client_round[cid] == round_idx:
            raise ValueError('TRIP requires exactly one complete client epoch per communication round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                model = self.gpu_models[gpu_id]
                # Source creates fresh AdamW inside its round loop; local epochs
                # of that round share it. Prior moments must not be restored.
                optimizer = self._make_optimizer([model.trip_prompt.experts])
                for group in optimizer.param_groups:
                    group['lr'] = self.args.lr * self.args.trip_gamma ** round_idx
                self.gpu_optimizers[gpu_id] = optimizer
                parts = train_trip_vlm(model, dataloader, optimizer, f'cuda:{gpu_id}',
                                       self.args.trip_anchor, self.args.trip_loss_chunk_tokens)
                self._save_client_from_gpu(cid, gpu_id)
                parts['learning_rate'] = optimizer.param_groups[0]['lr']
                self.last_train_components[cid] = parts
                self.client_round[cid] = round_idx
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return parts['total_loss'], 0.

    def server_aggre(self):
        if any(r != self.completed_rounds for r in self.client_round):
            raise RuntimeError('All visible TRIP clients must finish before aggregation')
        self.router_state_dict()
        super().server_aggre()
        self.completed_rounds += 1

    def router_state_dict(self):
        keys = self.gpu_models[0].trip_prompt.route_keys.detach().cpu().clone()
        for model in self.gpu_models.values():
            if not torch.equal(model.trip_prompt.route_keys.detach().cpu(), keys):
                raise ValueError('TRIP fixed keys differ across replicas; expert identities are inconsistent')
        return {'route_keys': keys}

    @torch.no_grad()
    def load_router_state_dict(self, state):
        expected = self.gpu_models[0].trip_prompt.route_keys
        if (not isinstance(state, dict) or set(state) != {'route_keys'}
                or state['route_keys'].shape != expected.shape
                or not torch.isfinite(state['route_keys']).all()):
            raise ValueError('Missing/incompatible TRIP static routing keys')
        keys = state['route_keys'].detach().float().cpu()
        if not torch.allclose(keys @ keys.T, torch.eye(len(keys)), atol=1e-5, rtol=1e-5):
            raise ValueError('TRIP routing keys must be orthonormal')
        for model in self.gpu_models.values():
            model.trip_prompt.route_keys.copy_(keys.to(model.trip_prompt.route_keys.device))
            model.trip_prompt._route_cache.clear()

    def load_client_adapter(self, cid, state):
        if set(state) != {EXPERT_KEY} or state[EXPERT_KEY].shape != self.server_adapter[EXPERT_KEY].shape:
            raise ValueError('Incompatible TRIP client expert bank')
        super().load_client_adapter(cid, state)

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, client_round=list(self.client_round))
        return state

    def validate_training_state(self, state):
        super().validate_training_state(state)
        count, rounds = state.get('completed_rounds'), state.get('client_round')
        if (not isinstance(count, int) or not 0 <= count <= self.args.iters
                or rounds != [count - 1] * self.args.n_clients):
            raise ValueError('Inconsistent TRIP completed/client rounds')

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        self.completed_rounds = state['completed_rounds']
        self.client_round = copy.deepcopy(state['client_round'])
