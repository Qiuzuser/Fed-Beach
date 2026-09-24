"""FedSDAF-LLaVA†: dual adapters, alternating BKD, corrected shared SCAFFOLD.

Aggregation follows paper Eq.6. Released-code optimizer and schedule defaults
are retained; known source defects/extra GA are documented, not reproduced.
"""
import copy

import torch

from alg.base_vlm import FedVLMBase
from alg.fedavglora_vlm import fedavglora_vlm, _cpu_snapshot
from alg.fedpego_vlm import _float_trainable, _restore_dtypes
from network.fedsdaf_vlm import (
    is_shared, is_private, restore_trainability, set_phase, start_round, stage_objective,
)
from util.train_vlm import eval_vlm


SDAF_PROTOCOL = 'fedsdaf_llava_paper_fedavg_corrected_shared_scaffold_v1'


def fedsdaf_config(args):
    return {
        'implementation': SDAF_PROTOCOL,
        'reference': 'pizzareapers/FedSDAF@d8c531abc7775d3a8f8491cefe126524ab7bf45a',
        'variant': 'LLaVA adaptation; paper Eq.6 aggregation, source dual-adapter BKD/optimizer recipe',
        'frozen': ['CLIP', 'all original Mistral parameters'],
        'adapter': 'after every FFN: biased Linear -> GELU -> biased Linear; PyTorch default init',
        'width': args.adapter_size, 'default_width': 'hidden_size // 4 (Mistral-7B: 1024)',
        'normalization': 'source added LayerNorm after residual; single shared and dual local copies',
        'global': 'LN(h + invariant(h))',
        'dual_training': 'local_LN(h + .5 * round_start_invariant(h) + .5 * aware(h))',
        'personal': 'broadcast_LN(h + .5 * broadcast_invariant(h) + .5 * private_aware(h))',
        'mhsa': 'not used: absent from executed source forward and supplied adaptation images',
        'loss': 'each phase: causal answer CE + KL(detached teacher || student); coefficient=1, T=1',
        'order': 'dual teacher -> single update -> recomputed single teacher -> dual update (4 forwards)',
        'projector': 'full trainable shared projector; updated in single phase, frozen in dual phase',
        'optimizer': 'SCAFFOLD-corrected torch.optim.SGD; private branch uses zero control correction',
        'lr': args.lr, 'momentum': .9, 'weight_decay': args.weight_decay,
        'dampening': 0, 'nesterov': False, 'no_decay_exclusions': [],
        'optimizer_state': 'private per client, persistent across rounds and resume; FP32 momentum',
        'scheduler': 'StepLR, step_size=local_epochs*iters, gamma=.1; step once per local epoch',
        'schedule_horizon': args.local_epochs * args.iters,
        'warmup': 0, 'max_grad_norm': None,
        'aggregation': 'paper Eq.6 training-QA-count FedAvg, shared invariant/norm/full projector only',
        'controls': 'shared only; ci_new=ci-c+(round_start-local)/(num_batches*lr); weighted c_new',
        'source_corrections': ['nonzero actual local deltas', 'restore missing lr denominator in control update',
                               'no shared controls for noncommunicated private parameters',
                               'no zero-gradient server optimizer step; paper parameter averaging',
                               'no source target-domain checkpoint selection'],
        'source_GA': 'excluded: use paper Eq.6; released source additionally uses validation-adjusted GA weights',
        'norm_broadcast': 'shared LayerNorm copied into dual norm on broadcast as source; private aware untouched',
        'communication': 'shared BF16 parameters plus FP32 shared control tensors in BOTH directions',
        'precision': 'nonquantized BF16 forward/weights, FP32 optimizer arithmetic/momentum/controls',
        'G_U': 'shared branch only; U never supplies training, controls or selection data',
        'P': 'broadcast shared state + own private aware adapter',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


class ScaffoldSGD(torch.optim.SGD):
    """Source update ordering, with FP32 momentum even after BF16 state loading."""
    @torch.no_grad()
    def step(self, corrections=None, closure=None):
        if corrections is not None:
            params = [p for g in self.param_groups for p in g['params']]
            if len(corrections) != len(params):
                raise ValueError('SCAFFOLD control/parameter count mismatch')
            for p, correction in zip(params, corrections):
                if p.grad is not None and correction is not None:
                    p.grad.add_(correction.to(device=p.device, dtype=p.grad.dtype))
        return super().step(closure)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict otherwise casts saved FP32 momentum to the
        # BF16 parameter dtype and irreversibly discards precision on each swap.
        for saved_group, group in zip(state_dict['param_groups'], self.param_groups):
            for idx, p in zip(saved_group['params'], group['params']):
                saved = state_dict['state'].get(idx, {})
                if 'momentum_buffer' in saved:
                    self.state[p]['momentum_buffer'] = saved['momentum_buffer'].to(
                        device=p.device, dtype=torch.float32, copy=True)


def _step(loss, optimizer, corrections):
    if not torch.isfinite(loss).all():
        raise FloatingPointError('Non-finite FedSDAF loss; refuse to aggregate this round')
    loss.backward()  # Finish checkpoint recomputation before switching branches.
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    dtypes = _float_trainable(parameters)
    try:
        torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
        optimizer.step(corrections)
    finally:
        _restore_dtypes(parameters, dtypes)
    optimizer.zero_grad(set_to_none=True)


def train_fedsdaf_vlm(model, loader, optimizer, corrections):
    model.set_prompt_training_mode()  # Frozen dropout off, activation checkpointing on.
    model.hf_model.model.mm_projector.train()
    totals = dict(shared_ce=0., shared_kl=0., shared_loss=0.,
                  personal_ce=0., personal_kl=0., personal_loss=0., total_loss=0.)
    batches = 0
    try:
        for images, questions, answers in loader:
            batch = model.prepare_feddat_batch(images, questions, answers)
            optimizer.zero_grad(set_to_none=True)
            set_phase(model.hf_model.model, 'dual', train=True)
            with torch.no_grad():
                teacher, expected = model.forward_feddat_logits(batch)
            set_phase(model.hf_model.model, 'global', train=True)
            student, targets = model.forward_feddat_logits(batch)
            if not torch.equal(expected, targets):
                raise ValueError('FedSDAF answer-token alignment mismatch')
            shared, ce_s, kl_s = stage_objective(student, targets, teacher)
            _step(shared, optimizer, corrections)
            del student, teacher
            # Official FedSDAF recomputes the single teacher AFTER its update.
            with torch.no_grad():
                teacher, expected = model.forward_feddat_logits(batch)
            set_phase(model.hf_model.model, 'dual', train=True)
            student, targets = model.forward_feddat_logits(batch)
            if not torch.equal(expected, targets):
                raise ValueError('FedSDAF answer-token alignment mismatch')
            personal, ce_p, kl_p = stage_objective(student, targets, teacher)
            _step(personal, optimizer, corrections)
            for key, value in zip(totals, (ce_s, kl_s, shared, ce_p, kl_p, personal, shared + personal)):
                totals[key] += value.detach().item()
            batches += 1
    finally:
        optimizer.zero_grad(set_to_none=True)
        restore_trainability(model.hf_model.model)
    if not batches:
        raise ValueError('FedSDAF requires a nonempty complete local epoch')
    return {k: v / batches for k, v in totals.items()}


class fedsdaf_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = SDAF_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'fedsdaf'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('FedSDAF benchmark requires one complete local epoch')
        FedVLMBase.__init__(self, args)
        for model in self.gpu_models.values():
            expected = {n for n, p in model.named_parameters() if is_shared(n) or is_private(n)}
            if not expected or expected != {n for n, p in model.named_parameters() if p.requires_grad}:
                raise ValueError('FedSDAF may train only added adapters/norms and full projector')
        self._init_runtime()

    def _init_runtime(self):
        self.server_adapter = {k: v for k, v in self.server_adapter.items() if is_shared(k)}
        self.server_control = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in self.server_adapter.items()}
        self.client_controls = [copy.deepcopy(self.server_control) for _ in range(self.args.n_clients)]
        self.client_scheduler_states = [None] * self.args.n_clients
        self.completed_rounds, self.client_round = 0, [-1] * self.args.n_clients
        self.last_train_components = {}

    def _make_optimizer(self, params):
        return ScaffoldSGD(params, lr=self.args.lr, momentum=.9, weight_decay=self.args.weight_decay,
                           dampening=0, nesterov=False)

    def _scheduler(self, cid, optimizer):
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, self.args.local_epochs * self.args.iters, gamma=.1)
        state = self.client_scheduler_states[cid]
        if state is not None:
            scheduler.load_state_dict(copy.deepcopy(state))
        elif self.completed_rounds:
            raise ValueError('Missing FedSDAF persistent scheduler state')
        return scheduler

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('FedSDAF requires a nonempty complete local epoch')
        if round_idx != self.completed_rounds or self.client_round[cid] == round_idx:
            raise ValueError('FedSDAF requires exactly one epoch per client per round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                model = self.gpu_models[gpu_id]
                restore_trainability(model.hf_model.model)
                self._load_client_to_gpu(cid, gpu_id)
                start_round(model.hf_model.model)
                optimizer = self.gpu_optimizers[gpu_id]
                scheduler = self._scheduler(cid, optimizer)
                lr = optimizer.param_groups[0]['lr']
                names = {id(p): n for n, p in model.hf_model.named_parameters()}
                corrections = [
                    (self.server_control[names[id(p)]] - self.client_controls[cid][names[id(p)]]).to(p.device)
                    if is_shared(names[id(p)]) else None
                    for group in optimizer.param_groups for p in group['params']]
                parts = train_fedsdaf_vlm(model, dataloader, optimizer, corrections)
                del corrections
                scheduler.step()
                self._save_client_from_gpu(cid, gpu_id)
                self.client_scheduler_states[cid] = copy.deepcopy(scheduler.state_dict())
                # Source UpdateLocalControl forgot lr; its docstring gives the
                # correct Option-II expression. Use actual round-start weights.
                for key, initial in self.server_adapter.items():
                    local = self.client_adapters[cid][key]
                    self.client_controls[cid][key] = (
                        self.client_controls[cid][key] - self.server_control[key]
                        + (initial.float() - local.float()) / (len(dataloader) * lr))
                parts['ending_lr'] = optimizer.param_groups[0]['lr']
                self.last_train_components[cid] = parts
                self.client_round[cid] = round_idx
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return parts['total_loss'], 0.

    def server_aggre(self):
        if any(r != self.completed_rounds for r in self.client_round):
            raise RuntimeError('All visible FedSDAF clients must finish before aggregation')
        weights = self.client_weight
        averaged, controls = {}, {}
        for key, original in self.server_adapter.items():
            if not is_shared(key):
                raise ValueError('FedSDAF server cannot contain private aware parameters')
            avg = torch.zeros_like(original, dtype=torch.float32)
            ctl = torch.zeros_like(avg)
            for state, control, weight in zip(self.client_adapters, self.client_controls, weights):
                avg.add_(state[key].float(), alpha=weight)
                ctl.add_(control[key], alpha=weight)
            if not torch.isfinite(avg).all() or not torch.isfinite(ctl).all():
                raise FloatingPointError('Non-finite FedSDAF aggregation/control state')
            averaged[key], controls[key] = avg.to(original.dtype), ctl
        self.server_adapter, self.server_control = averaged, controls
        for state in self.client_adapters:
            for key, value in averaged.items():
                state[key] = value.clone()
                if '.sdaf_norm.' in key:
                    state[key.replace('.sdaf_norm.', '.sdaf_private_norm.')] = value.clone()
        self.completed_rounds += 1

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        shared = self._state_numel({k: v for k, v in state.items() if is_shared(k)})
        return shared, self._state_numel(state) - shared

    def communication_upload_bytes(self, cid):
        return (self._state_bytes({k: v for k, v in self.client_adapters[cid].items() if is_shared(k)})
                + self._state_bytes(self.client_controls[cid]))

    def communication_download_bytes(self, cid):
        return self._state_bytes(self.server_adapter) + self._state_bytes(self.server_control)

    def _evaluate(self, state, dataloader, gpu_id, max_samples, personal):
        with self.gpu_locks[gpu_id]:
            model = self.gpu_models[gpu_id]
            model.load_fedsdaf_state(state, global_only=not personal)
            model._sdaf_infer_mode = 'personal' if personal else 'global'
            try:
                return eval_vlm(model, dataloader, f'cuda:{gpu_id}', max_samples=max_samples,
                                max_new_tokens=self.args.max_new_tokens)
            finally:
                model._sdaf_infer_mode = 'global'
                set_phase(model.hf_model.model, 'global')

    def client_eval(self, cid, dataloader, max_samples=None):
        return self._evaluate(self.client_adapters[cid], dataloader, cid % self.n_gpus, max_samples, True)

    def server_eval(self, dataloader, max_samples=None):
        return self._evaluate(self.server_adapter, dataloader, 0, max_samples, False)

    def load_server_adapter(self, state):
        for model in self.gpu_models.values():
            model.load_fedsdaf_state(state, global_only=True)
        self.server_adapter = _cpu_snapshot(state)

    def load_client_adapter(self, cid, state):
        self._validate_tensors(state, self.client_adapters[cid])
        self.client_adapters[cid] = _cpu_snapshot(state)

    @staticmethod
    def _validate_tensors(state, expected, dtype=None):
        if (not isinstance(state, dict) or state.keys() != expected.keys()
                or any(not torch.is_tensor(state[k]) or state[k].shape != v.shape
                       or (dtype is not None and state[k].dtype != dtype)
                       or not torch.isfinite(state[k]).all() for k, v in expected.items())):
            raise ValueError('Invalid FedSDAF tensor/control checkpoint')

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, client_round=list(self.client_round),
                     server_control=_cpu_snapshot(self.server_control),
                     client_controls=_cpu_snapshot(self.client_controls))
        return state

    def validate_training_state(self, state):
        shadow = dict(state) if isinstance(state, dict) else state
        if isinstance(shadow, dict):
            shadow['schedulers'] = [None] * self.args.n_clients
        super().validate_training_state(shadow)
        count = state.get('completed_rounds')
        if (not isinstance(count, int) or not 0 <= count <= self.args.iters
                or state.get('client_round') != [count - 1] * self.args.n_clients
                or len(state.get('schedulers', [])) != self.args.n_clients
                or len(state.get('client_controls', [])) != self.args.n_clients):
            raise ValueError('Invalid FedSDAF round state')
        for scheduler in state['schedulers']:
            if scheduler is None and count == 0:
                continue
            if (not isinstance(scheduler, dict) or scheduler.get('last_epoch') != count
                    or scheduler.get('step_size') != self.args.iters * self.args.local_epochs
                    or scheduler.get('gamma') != .1):
                raise ValueError('Invalid FedSDAF StepLR checkpoint')
        self._validate_tensors(state.get('server_control'), self.server_control, torch.float32)
        for control in state['client_controls']:
            self._validate_tensors(control, self.server_control, torch.float32)

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        self.completed_rounds = state['completed_rounds']
        self.client_round = list(state['client_round'])
        self.server_control = _cpu_snapshot(state['server_control'])
        self.client_controls = _cpu_snapshot(state['client_controls'])
