"""FedDAT-LLaVA: alternating shared/private adapter updates with a round-start teacher."""
import copy

import torch

from alg.base_vlm import FedVLMBase
from alg.fedavglora_vlm import fedavglora_vlm
from alg.fedpego_vlm import _float_trainable, _restore_dtypes
from network.feddat_vlm import stage_objective
from util.train_vlm import eval_vlm


FEDDAT_PROTOCOL = 'feddat_llava_relu_alternating_reverse_kl_frozen_hat_v2'


def feddat_config(args):
    return {
        'implementation': FEDDAT_PROTOCOL,
        'reference': 'FedDAT@8ed970aa0903276f09735d38b14cabc1c57db6e7',
        'source': 'src/train_albef.sh + task_trainer.py + train_vqa_crossvqa.py',
        'frozen': ['CLIP', 'all original Mistral parameters', 'round-start shared adapter copy'],
        'trainable': ['complete projector', 'shared As and private Ac after every Mistral FFN'],
        'adapter': 'biased Linear -> ReLU -> biased Linear; Normal(0,0.02) weights, zero bias',
        'adapter_size_override': args.adapter_size, 'reduction_factor': args.dat_reduction_factor,
        'default_width': 'Mistral hidden_size // reduction_factor (4096 // 16 = 256)',
        'teacher': 'h + 0.5 * frozen_round_start_As(h) + 0.5 * private_Ac(h)',
        'loss': 'alternating (answer CE + coefficient * T^2 KL(student || teacher.detach())) / 2',
        'alpha': args.dat_alpha, 'beta': args.dat_beta, 'temperature': args.dat_temperature,
        'kl_difference': 'paper/image direction; released kl_div computes teacher || student',
        'coefficient_schedule': 'constant as released code; no paper-only exponential ramp',
        'update_order': 'DAT no_grad target; As/projector step; DAT Ac/projector step with pre-step As target',
        'optimizer': 'torch.optim.AdamW', 'lr': args.lr, 'betas': [.9, .98], 'eps': 1e-8,
        'weight_decay': args.weight_decay, 'no_decay': ['bias', 'LayerNorm.weight'],
        'lifecycle': 'new optimizer and scheduler per client per communication round',
        'scheduler': 'linear warmup then polynomial power=1 decay to zero; two scheduler steps per batch',
        'schedule_epochs': args.dat_schedule_epochs, 'warmup_ratio': args.warmup_ratio,
        'schedule_horizon': 'len(client_loader) * schedule_epochs, as source num_epochs (default 15)',
        'max_grad_norm': None,
        'aggregation': 'equal visible-client weights, source main.py nums=[1,...,1]; As and projector only',
        'G_U': 'As only, no client private state',
        'P': 'DAT with retained round-start frozen hat and own Ac, broadcast projector',
        'precision': 'non-quantized BF16 forward/weights; FP32 AdamW moments and updates, then cast back',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def feddat_scheduler(optimizer, batches, schedule_epochs=15, warmup_ratio=.1):
    # Exact source schedule: max_steps uses num_epochs, NOT local_epochs, and
    # train_step advances twice per batch. It restarts every communication round.
    total = batches * schedule_epochs
    warmup = int(total * warmup_ratio)
    if total < 1 or not 0 <= warmup < total:
        raise ValueError('Invalid FedDAT warmup/schedule horizon')
    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0., (total - step) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _step_feddat(loss, parameters, optimizer, scheduler):
    if not torch.isfinite(loss).all():
        raise FloatingPointError('Non-finite FedDAT objective; round cannot be aggregated')
    # Complete backward in the current branch BEFORE changing mode/weights:
    # activation checkpoint recomputation must see exactly the same branch.
    loss.backward()
    dtypes = _float_trainable(parameters)
    try:
        torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
        optimizer.step()
    finally:
        _restore_dtypes(parameters, dtypes)
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def train_feddat_vlm(model, loader, optimizer, scheduler, device, alpha=1., beta=1., temperature=3.):
    model.set_prompt_training_mode()  # Frozen backbone eval; live checkpoint dispatcher.
    model.hf_model.model.mm_projector.train()
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    totals = dict(shared_ce=0., shared_kl=0., shared_loss=0.,
                  personal_ce=0., personal_kl=0., personal_loss=0., total_loss=0.)
    batches = 0
    try:
        for images, questions, answers in loader:
            batch = model.prepare_feddat_batch(images, questions, answers)
            optimizer.zero_grad(set_to_none=True)
            model.set_feddat_phase('dat')
            with torch.no_grad():
                target_dat, expected_targets = model.forward_feddat_logits(batch)
            model.set_feddat_phase('global')
            shared_logits, targets = model.forward_feddat_logits(batch)
            if not torch.equal(expected_targets, targets):
                raise ValueError('FedDAT answer-token targets are misaligned')
            shared_loss, shared_ce, shared_kl = stage_objective(
                shared_logits, targets, target_dat, alpha, temperature)
            target_shared = shared_logits.detach().clone()  # Official pre-update As prediction.
            _step_feddat(shared_loss, parameters, optimizer, scheduler)
            del target_dat, shared_logits
            model.set_feddat_phase('dat')
            personal_logits, personal_targets = model.forward_feddat_logits(batch)
            if not torch.equal(personal_targets, targets):
                raise ValueError('FedDAT answer-token targets changed between updates')
            personal_loss, personal_ce, personal_kl = stage_objective(
                personal_logits, targets, target_shared, beta, temperature)
            _step_feddat(personal_loss, parameters, optimizer, scheduler)
            parts = (shared_ce, shared_kl, shared_loss, personal_ce, personal_kl,
                     personal_loss, shared_loss + personal_loss)
            for key, value in zip(totals, parts):
                totals[key] += value.detach().item()
            batches += 1
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.restore_feddat_trainability()
    if not batches:
        raise ValueError('FedDAT requires a nonempty complete local epoch')
    return {key: value / batches for key, value in totals.items()}


class feddat_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = FEDDAT_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'feddat'
        if args.local_epochs != 1:
            raise ValueError('FedDAT benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        for model in self.gpu_models.values():
            expected = {n for n, p in model.named_parameters()
                        if self._is_global_key(n) or '.adapter_c.' in n}
            if {n for n, p in model.named_parameters() if p.requires_grad} != expected:
                raise ValueError('FedDAT trainable scope must be shared/local adapters and projector')
        self.server_adapter = {k: v for k, v in self.server_adapter.items() if self._is_global_key(k)}
        # GPU replicas' random As are synchronized by the base class; refresh
        # hats after that synchronization, not before.
        for model in self.gpu_models.values():
            model._update_feddat_hat()
        frozen = self.gpu_models[0].feddat_frozen_state_dict()
        self.client_frozen_adapters = [copy.deepcopy(frozen) for _ in range(args.n_clients)]
        self.client_scheduler_states = [None] * args.n_clients
        self.completed_rounds, self.client_round = 0, [-1] * args.n_clients
        self.last_train_components = {}

    @property
    def client_weight(self):
        return [1. / self.args.n_clients] * self.args.n_clients

    @staticmethod
    def _is_global_key(key):
        return '.adapter_s.' in key or 'mm_projector' in key

    def _make_optimizer(self, params):
        # Base construction supplies parameter objects. Names are needed for
        # official bias/LayerNorm no-decay groups; search already built replicas.
        names = {id(p): n for model in self.gpu_models.values() for n, p in model.named_parameters()}
        decay, no_decay = [], []
        for p in params:
            (no_decay if any(term in names[id(p)] for term in ('bias', 'LayerNorm.weight')) else decay).append(p)
        return torch.optim.AdamW([{'params': decay, 'weight_decay': self.args.weight_decay},
                                  {'params': no_decay, 'weight_decay': 0.}],
                                 lr=self.args.lr, betas=(.9, .98), eps=1e-8)

    def _load_client_to_gpu(self, cid, gpu_id):
        model = self.gpu_models[gpu_id]
        model.load_trainable_state_dict(self.client_adapters[cid])
        model.load_feddat_frozen_state_dict(self.client_frozen_adapters[cid])

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('FedDAT requires a nonempty complete local epoch')
        if round_idx != self.completed_rounds or self.client_round[cid] == round_idx:
            raise ValueError('FedDAT requires one client epoch per communication round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                model = self.gpu_models[gpu_id]
                model.restore_feddat_trainability()
                model._update_feddat_hat()
                self.client_frozen_adapters[cid] = model.feddat_frozen_state_dict()
                optimizer = self._make_optimizer([p for p in model.parameters() if p.requires_grad])
                self.gpu_optimizers[gpu_id] = optimizer
                scheduler = feddat_scheduler(optimizer, len(dataloader), self.args.dat_schedule_epochs,
                                              self.args.warmup_ratio)
                parts = train_feddat_vlm(model, dataloader, optimizer, scheduler, f'cuda:{gpu_id}',
                                         self.args.dat_alpha, self.args.dat_beta, self.args.dat_temperature)
                self._save_client_from_gpu(cid, gpu_id)
                self.client_scheduler_states[cid] = copy.deepcopy(scheduler.state_dict())
                parts['ending_lr'] = optimizer.param_groups[0]['lr']
                self.last_train_components[cid] = parts
                self.client_round[cid] = round_idx
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return parts['total_loss'], 0.

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        shared = self._state_numel({k: v for k, v in state.items() if self._is_global_key(k)})
        return shared, self._state_numel(state) - shared

    def communication_upload_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.client_adapters[cid].items() if self._is_global_key(k)})

    def communication_download_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.server_adapter.items() if self._is_global_key(k)})

    def client_eval(self, cid, dataloader, max_samples=None):
        gpu_id = cid % self.n_gpus
        with self.gpu_locks[gpu_id]:
            self._load_client_to_gpu(cid, gpu_id)
            model = self.gpu_models[gpu_id]
            model._feddat_infer_mode = 'personal'
            try:
                return eval_vlm(model, dataloader, f'cuda:{gpu_id}', max_samples=max_samples)
            finally:
                model._feddat_infer_mode = 'global'
                model._set_feddat_mode('global')

    def server_eval(self, dataloader, max_samples=None):
        with self.gpu_locks[0]:
            model = self.gpu_models[0]
            model._load_feddat_state(self.server_adapter, global_only=True)
            model._feddat_infer_mode = 'global'
            model._set_feddat_mode('global')
            return eval_vlm(model, dataloader, 'cuda:0', max_samples=max_samples)

    def server_aggre(self):
        if any(r != self.completed_rounds for r in self.client_round):
            raise RuntimeError('All visible FedDAT clients must finish before aggregation')
        agg = {}
        for key, original in self.server_adapter.items():
            if not self._is_global_key(key):
                raise ValueError('FedDAT server must not store private parameters')
            value = torch.zeros_like(original, dtype=torch.float32)
            for state, weight in zip(self.client_adapters, self.client_weight):
                value.add_(state[key].float(), alpha=weight)
            agg[key] = value.to(original.dtype)
        self.server_adapter = agg
        for state in self.client_adapters:
            for key, value in agg.items():
                state[key] = value.clone()
        self.completed_rounds += 1

    def load_server_adapter(self, state):
        for model in self.gpu_models.values():
            model._load_feddat_state(state, global_only=True)
        self.server_adapter = copy.deepcopy(state)

    def load_client_adapter(self, cid, state):
        expected = self.client_adapters[cid]
        if state.keys() != expected.keys() or any(state[k].shape != v.shape for k, v in expected.items()):
            raise ValueError('Incompatible FedDAT client adapter state')
        self.client_adapters[cid] = copy.deepcopy(state)

    def frozen_state_dict(self):
        return copy.deepcopy(self.client_frozen_adapters)

    def load_frozen_state_dict(self, states):
        if not isinstance(states, list) or len(states) != self.args.n_clients:
            raise ValueError('Missing FedDAT round-start frozen teacher snapshots')
        expected = self.client_frozen_adapters[0]
        for state in states:
            if state.keys() != expected.keys() or any(state[k].shape != v.shape for k, v in expected.items()):
                raise ValueError('Incompatible FedDAT frozen teacher state')
        self.client_frozen_adapters = copy.deepcopy(states)

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, client_round=list(self.client_round))
        return state

    def validate_training_state(self, state):
        # Parent validates optimizer/RNG. Its cosine-specific scheduler schema
        # is irrelevant here, since this method restarts LambdaLR every round.
        shadow = dict(state) if isinstance(state, dict) else state
        if isinstance(shadow, dict):
            shadow['schedulers'] = [None] * self.args.n_clients
        super().validate_training_state(shadow)
        count = state.get('completed_rounds')
        schedulers = state.get('schedulers', [])
        if (not isinstance(count, int) or not 0 <= count <= self.args.iters
                or state.get('client_round') != [count - 1] * self.args.n_clients
                or len(schedulers) != self.args.n_clients
                or any(s is not None and not {'last_epoch', 'base_lrs', 'lr_lambdas'} <= s.keys() for s in schedulers)):
            raise ValueError('Inconsistent FedDAT round/scheduler state')

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        self.completed_rounds = state['completed_rounds']
        self.client_round = list(state['client_round'])
