"""SubFLOT‡-LLaVA† following the user's structured adaptation (PDF pp23–35).

Compact OT scores -> exact parameter-budget selection -> personalized anchors
-> source SAR SGD -> overlap-aware aggregation. This is not neuron pruning.
"""
import copy
import math
import time

import numpy as np
import torch

from alg.base_vlm import FedVLMBase
from alg.fedavglora_vlm import fedavglora_vlm, _cpu_snapshot
from alg.fedpego_vlm import _float_trainable, _restore_dtypes
from network.subflot_vlm import (
    unit_name, unit_names, is_projector, select_units, training_mode,
    candidate_state, load_state, compact_descriptor, ot_discrepancy, budget_selection,
)
from util.train_vlm import eval_vlm


SUBFLOT_PROTOCOL = 'subflot_structured_ot_history_sar_overlap_v1'


def subflot_config(args):
    return {
        'implementation': SUBFLOT_PROTOCOL,
        'reference': 'jiangz20/SubFLOT@ca55bf34906931dc4abb6475a452c06371a24163',
        'adaptation': 'Pami reconstruction PDF pp23–35; structured selective tuning, not neuron pruning',
        'frozen': 'CLIP, token embeddings, all RMSNorms, lm_head, unselected attention/MLP modules',
        'units': 'original self_attn Q/K/V/O or MLP gate/up/down; 64 units for Mistral-7B',
        'projector': 'complete; always trained with SAR and sample-weighted FedAvg; outside budget',
        'optimizer': 'PerturbedGradientDescent (stateless proximal SGD)',
        'lr': args.lr, 'momentum': 0., 'weight_decay': 0., 'max_grad_norm': None,
        'mu': args.subflot_mu, 'dynamic_mu': bool(args.subflot_dynamic_mu),
        'SAR': 'CE + 0.5*mu*(1-selected_LLM_params/full_LLM_params)*squared_distance_to_dispatch_anchor',
        'SAR_code_difference': 'matches source optimizer; paper Eq8 lacks the 0.5 factor',
        'lr_decay': args.subflot_lr_decay,
        'lr_schedule': 'lr * decay ** zero_based_round; default 1 equals source decay=False',
        'mix_ratio': args.subflot_mix_ratio,
        'anchor': 'alpha*same-index global + (1-alpha)*history; projector is global, no channel remapping',
        'budget_ratio': args.subflot_budget_ratio, 'client_budgets': args.subflot_client_budgets,
        'budget_denominator': 'all original Mistral parameters, excluding CLIP and projector',
        'budget_source': '5% example from reconstruction PDF, not CNN pruning ratios in official code',
        'mlp_groups': args.subflot_mlp_groups,
        'descriptors': 'per-Q-head Q/K/V/O Frobenius norms with shared GQA K/V; grouped gate/up/down norms',
        'OT': 'row-normalized descriptors; squared Euclidean/sum cost; uniform exact EMD via assignment',
        'selection': 'exact 0/1 parameter knapsack; no added global-importance score or client probe',
        'zero_score_tie': 'maximize used budget, then fixed seed+client permutation (no data)',
        'history': 'last trained selected weights; previous global for all other modules during OTP',
        'aggregation': 'same-module weighted mean over selecting clients; empty module unchanged; no neuron OTA',
        'P': 'post-aggregation personalized dispatch for next round; not pre-aggregation local weights',
        'G_U': 'canonical global model; U never supplies weights, history or data for selection',
        'communication': 'selected weights+indices up; changed-global union and personalized anchors+indices down',
        'precision': 'nonquantized BF16 model; FP32 SGD/aggregation; FP64 compact OT',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


class PerturbedGradientDescent(torch.optim.Optimizer):
    """Independent implementation of the released SAR update equation."""
    def __init__(self, params, lr, mu=0.):
        super().__init__(params, dict(lr=lr, mu=mu))

    @torch.no_grad()
    def step(self, anchors):
        parameters = [p for g in self.param_groups for p in g['params']]
        if len(anchors) != len(parameters):
            raise ValueError('SAR needs one fixed round-start anchor per trainable parameter')
        cursor = 0
        for group in self.param_groups:
            for p in group['params']:
                anchor = anchors[cursor]
                cursor += 1
                if p.grad is None:
                    raise RuntimeError('Selected SubFLOT parameter received no task gradient')
                direction = p.grad.add(p.detach() - anchor.to(p.device, p.dtype), alpha=group['mu'])
                if not torch.isfinite(direction).all():
                    raise FloatingPointError('Non-finite SAR update')
                p.add_(direction, alpha=-group['lr'])


def train_subflot(model, loader, selected, optimizer):
    training_mode(model, selected)
    params = [p for g in optimizer.param_groups for p in g['params']]
    # Only the selected budget and projector are copied, never a second 7B model.
    anchors = [p.detach().clone() for p in params]
    mu = optimizer.param_groups[0]['mu']
    totals = dict(task_loss=0., sar_loss=0., total_loss=0.)
    batches = samples = 0
    started = time.monotonic()
    try:
        for images, questions, answers in loader:
            optimizer.zero_grad(set_to_none=True)
            task = model.forward_loss(images, questions, answers, model.input_device)
            if not torch.isfinite(task).all():
                raise FloatingPointError('Non-finite SubFLOT answer CE')
            task.backward()
            dtypes = _float_trainable(params)
            try:
                with torch.no_grad():
                    penalty = sum((p.detach() - a.float()).square().sum().item()
                                  for p, a in zip(params, anchors)) * (mu / 2.)
                optimizer.step(anchors)
            finally:
                _restore_dtypes(params, dtypes)
            totals['task_loss'] += task.detach().item()
            totals['sar_loss'] += penalty
            totals['total_loss'] += task.detach().item() + penalty
            batches += 1
            samples += len(questions)
    finally:
        model.zero_grad(set_to_none=True)
    if not batches:
        raise ValueError('SubFLOT requires a nonempty complete local epoch')
    return {**{k: v / batches for k, v in totals.items()}, 'batches': batches, 'samples': samples,
            'lr': optimizer.param_groups[0]['lr'], 'mu_effective': mu,
            'seconds': time.monotonic() - started}


class subflot_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = SUBFLOT_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'subflot'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('SubFLOT benchmark requires one complete local epoch')
        FedVLMBase.__init__(self, args)
        self._init_subflot()
        print(f'[SubFLOT] {len(self.units)} attention/MLP units; ratios={self.ratios}; '
              f'LLM budget denominator={self.llm_params}; no neuron pruning')

    def _make_optimizer(self, params):
        return PerturbedGradientDescent(params, lr=self.args.lr)

    def _init_subflot(self):
        started = time.monotonic()
        model = self.gpu_models[0]
        cfg = model.hf_model.config
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.units = unit_names(model)
        self.server_adapter = candidate_state(model)
        self.unit_keys = {u: [k for k in self.server_adapter if unit_name(k) == u] for u in self.units}
        self.projector_keys = [k for k in self.server_adapter if is_projector(k)]
        self.costs = [sum(self.server_adapter[k].numel() for k in self.unit_keys[u]) for u in self.units]
        self.llm_params = sum(p.numel() for n, p in model.hf_model.named_parameters()
                              if not n.startswith('model.vision_tower.') and not is_projector(n))
        n = self.args.n_clients
        self.ratios = list(self.args.subflot_client_budgets or [self.args.subflot_budget_ratio] * n)
        if (len(self.ratios) != n or any(not math.isfinite(r) or not 0 < r < 1 for r in self.ratios)
                or not self.projector_keys or any(not keys for keys in self.unit_keys.values())):
            raise ValueError('SubFLOT requires a valid parameter budget per visible client and original Mistral units')
        self.budgets = [int(r * self.llm_params) for r in self.ratios]
        if min(self.budgets) < min(self.costs) or len(set(self.costs)) > 2:
            raise ValueError('SubFLOT budget must fit at least one unit of a homogeneous Mistral model')
        self.tie_orders = [np.random.default_rng(np.random.SeedSequence([self.args.seed, cid])).permutation(len(self.units)).tolist()
                           for cid in range(n)]
        self.global_descriptors = self._descriptors(self.server_adapter)
        self.history_states = [{} for _ in range(n)]
        self.selected, self.last_trained_selected = [[] for _ in range(n)], [[] for _ in range(n)]
        self.completed_rounds, self.prepared_round = 0, -1
        self.client_round = [-1] * n
        self.client_scheduler_states = [None] * n
        self.train_stats, self.training_scores = {}, {}
        self.last_payload = [dict(upload=0, download=0) for _ in range(n)]
        self.initial_download_bytes = 0
        self.updated_units = []
        self.server_round_seconds = 0.
        self._dispatch(self.server_adapter, self.global_descriptors, initial=True)
        self.initial_download_bytes = sum(x['download'] for x in self.last_payload)
        self.initial_server_seconds = time.monotonic() - started

    def _descriptors(self, state, units=None):
        return {u: compact_descriptor(state, u, self.heads, self.kv_heads, self.args.subflot_mlp_groups)
                for u in (self.units if units is None else units)}

    def _keys(self, chosen, projector=True):
        return (self.projector_keys if projector else []) + [k for u in chosen for k in self.unit_keys[u]]

    def _dispatch(self, previous_global, previous_descriptors, initial=False):
        started = time.monotonic()
        scores, anchors, selected = {}, [], []
        for cid, historical in enumerate(self.history_states):
            history_units = {unit_name(k) for k in historical}
            desc = dict(previous_descriptors)
            desc.update(self._descriptors(historical, history_units))
            row = [ot_discrepancy(self.global_descriptors[u], desc[u]) for u in self.units]
            choice = budget_selection(row, self.costs, self.budgets[cid], self.tie_orders[cid])
            chosen = [self.units[i] for i in choice]
            anchor = {k: self.server_adapter[k] for k in self.projector_keys}
            alpha = self.args.subflot_mix_ratio
            for key in self._keys(chosen, projector=False):
                global_value = self.server_adapter[key]
                prior = historical.get(key, previous_global[key])
                if prior is global_value:
                    anchor[key] = global_value  # read-only shared CPU initialization
                else:
                    anchor[key] = (alpha * global_value.float() + (1 - alpha) * prior.float()).to(global_value.dtype)
            anchors.append(anchor)
            selected.append(chosen)
            scores[cid] = row
            # At subsequent rounds the common projector arrives in the global
            # union broadcast. Only personalized module anchors are additional.
            amount = self._state_bytes({k: anchor[k] for k in self._keys(chosen, projector=initial)}) + 8 * len(chosen)
            with self._efficiency_lock:
                self._download_bytes += amount
            self.last_payload[cid]['download'] += amount
        self.client_adapters, self.selected, self.selection_scores = anchors, selected, scores
        self.dispatch_stats = dict(seconds=time.monotonic() - started, initial=initial)

    def prepare_round(self, round_idx, train_loaders):
        if round_idx != self.completed_rounds:
            raise ValueError('SubFLOT round does not match checkpoint progress')
        if self.prepared_round == round_idx:
            return
        if (len(train_loaders) != self.args.n_clients or any(
                loader is None or len(loader) == 0 or len(loader.dataset) != self.args.train_sample_counts[cid]
                for cid, loader in enumerate(train_loaders))):
            raise ValueError('SubFLOT requires the unchanged visible training clients')
        # OT/knapsack never iterates over these loaders (or any target data).
        self.last_payload = [dict(upload=0, download=0) for _ in self.ratios]
        self.train_stats = {}
        self.training_scores = copy.deepcopy(self.selection_scores)
        self.prepared_round = round_idx

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if (round_idx != self.completed_rounds or round_idx != self.prepared_round
                or self.client_round[cid] == round_idx or local_steps is not None):
            raise ValueError('SubFLOT needs exactly one full epoch per prepared client/round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            try:
                model = self.gpu_models[gpu_id]
                load_state(model, self.server_adapter)
                select_units(model, self.selected[cid])
                load_state(model, self.client_adapters[cid], full=False)
                rho = 1 - sum(self.costs[self.units.index(u)] for u in self.selected[cid]) / self.llm_params
                mu = self.args.subflot_mu * (rho if self.args.subflot_dynamic_mu else 1.)
                optimizer = PerturbedGradientDescent([p for p in model.parameters() if p.requires_grad],
                    lr=self.args.lr * self.args.subflot_lr_decay ** round_idx, mu=mu)
                self.gpu_optimizers[gpu_id] = optimizer
                stats = train_subflot(model, dataloader, self.selected[cid], optimizer)
                self.client_adapters[cid] = model.trainable_state_dict()
                self._validate_sparse(self.client_adapters[cid], self.selected[cid], projector=True)
                self.client_opt_states[cid] = _cpu_snapshot(optimizer.state_dict())
                self.train_stats[cid] = stats
                self.client_round[cid] = round_idx
                amount = self._state_bytes(self.client_adapters[cid]) + 8 * len(self.selected[cid])
                with self._efficiency_lock:
                    self._upload_bytes += amount
                self.last_payload[cid]['upload'] += amount
            finally:
                self._finish_memory_tracking(cid, devices)
        return stats['total_loss'], 0.

    def server_aggre(self):
        if (self.prepared_round != self.completed_rounds
                or any(r != self.completed_rounds for r in self.client_round)):
            raise RuntimeError('All visible SubFLOT clients must finish before aggregation')
        started = time.monotonic()
        old_global, old_descriptors = self.server_adapter, self.global_descriptors
        updated = [u for u in self.units if any(u in chosen for chosen in self.selected)]
        self.last_trained_selected = copy.deepcopy(self.selected)
        new_global = dict(old_global)
        counts = self.args.train_sample_counts
        for key in self._keys(updated):
            unit = unit_name(key)
            clients = [cid for cid in range(self.args.n_clients) if unit is None or unit in self.selected[cid]]
            denominator = sum(counts[cid] for cid in clients)
            average = torch.zeros_like(old_global[key], dtype=torch.float32)
            for cid in clients:
                average.add_(self.client_adapters[cid][key].float(), alpha=counts[cid] / denominator)
            if not torch.isfinite(average).all():
                raise FloatingPointError('Non-finite SubFLOT aggregate')
            new_global[key] = average.to(old_global[key].dtype)
        self.history_states = [{k: v for k, v in state.items() if unit_name(k)} for state in self.client_adapters]
        self.server_adapter = new_global
        self.global_descriptors = dict(old_descriptors)
        self.global_descriptors.update(self._descriptors(new_global, updated))
        self.updated_units = updated
        # All clients maintain the canonical global base for frozen/unselected
        # modules. Count this union separately from personalized anchor traffic.
        amount = self._state_bytes({k: new_global[k] for k in self._keys(updated)})
        with self._efficiency_lock:
            self._download_bytes += self.args.n_clients * amount
        for payload in self.last_payload:
            payload['download'] += amount
        self.completed_rounds += 1
        # P is this post-aggregation dispatch, also the next training start.
        # Computing it here avoids another OTP pass solely for evaluation.
        self._dispatch(old_global, old_descriptors)
        self.server_round_seconds = time.monotonic() - started

    def communication_upload_bytes(self, cid):
        return self.last_payload[cid]['upload']

    def communication_download_bytes(self, cid):
        return self.last_payload[cid]['download']

    def parameter_metrics(self, cid=0):
        chosen = self.last_trained_selected[cid] if self.completed_rounds else self.selected[cid]
        active = sum(self.server_adapter[k].numel() for k in self._keys(chosen))
        total = sum(p.numel() for p in self.gpu_models[0].hf_model.parameters())
        return dict(trainable_params=active, trainable_percentage=100 * active / total,
                    total_params=total, global_params=active, private_params=0)

    def global_private_parameter_counts(self, cid=0):
        return self.parameter_metrics(cid)['trainable_params'], 0

    def efficiency_snapshot(self):
        state = super().efficiency_snapshot()
        metrics = [self.parameter_metrics(cid) for cid in range(self.args.n_clients)]
        state.update(max(metrics, key=lambda m: m['trainable_params']))
        state['client_trainable_params'] = [m['trainable_params'] for m in metrics]
        state['client_budget_params'] = list(self.budgets)
        state['initial_anchor_download_bytes'] = self.initial_download_bytes
        return state

    def _evaluate(self, loader, cid, max_samples):
        if self.prepared_round == self.completed_rounds:
            raise RuntimeError('SubFLOT G/P/U must be evaluated after aggregation and dispatch')
        gpu_id = 0 if cid is None else cid % self.n_gpus
        with self.gpu_locks[gpu_id]:
            model = self.gpu_models[gpu_id]
            load_state(model, self.server_adapter)
            select_units(model, [] if cid is None else self.selected[cid])
            if cid is not None:
                load_state(model, self.client_adapters[cid], full=False)
            return eval_vlm(model, loader, f'cuda:{gpu_id}', max_samples=max_samples,
                            max_new_tokens=self.args.max_new_tokens)

    def server_eval(self, dataloader, max_samples=None):
        return self._evaluate(dataloader, None, max_samples)

    def client_eval(self, cid, dataloader, max_samples=None):
        return self._evaluate(dataloader, cid, max_samples)

    def _validate_sparse(self, state, selected, projector):
        expected = self._keys(selected, projector)
        if (not isinstance(state, dict) or state.keys() != set(expected) or any(
                not torch.is_tensor(state[k]) or state[k].shape != self.server_adapter[k].shape for k in expected)):
            raise ValueError('Invalid SubFLOT sparse module checkpoint')

    def server_adapter_state(self):
        return dict(self.server_adapter)

    def client_adapter_state(self, cid):
        if self.prepared_round == self.completed_rounds:
            raise ValueError('Save SubFLOT only after aggregation and dispatch')
        return dict(self.client_adapters[cid])

    def load_server_adapter(self, state):
        if (state.keys() != self.server_adapter.keys() or any(
                not torch.is_tensor(state[k]) or state[k].shape != v.shape for k, v in self.server_adapter.items())):
            raise ValueError('Invalid SubFLOT global candidate checkpoint')
        self.server_adapter = dict(state)
        self.global_descriptors = self._descriptors(state)

    def load_client_adapter(self, cid, state):
        selected = [u for u in self.units if any(unit_name(k) == u for k in state)]
        self._validate_sparse(state, selected, projector=True)
        if not selected or sum(self.costs[self.units.index(u)] for u in selected) > self.budgets[cid]:
            raise ValueError('SubFLOT client checkpoint exceeds parameter budget')
        self.selected[cid] = selected
        self.client_adapters[cid] = dict(state)

    def round_record(self):
        return dict(round=self.completed_rounds, trained_units=self.last_trained_selected,
                    next_dispatch_units=self.selected, training_scores=self.training_scores,
                    next_dispatch_scores=self.selection_scores, budgets=self.budgets,
                    updated_units=self.updated_units, train=self.train_stats,
                    dispatch=self.dispatch_stats, communication=self.last_payload,
                    server_seconds=self.server_round_seconds, initial_server_seconds=self.initial_server_seconds,
                    initial_anchor_download_bytes=self.initial_download_bytes,
                    client_params=[self.parameter_metrics(cid) for cid in range(self.args.n_clients)])

    def experiment_metadata(self):
        fields = ('alg', 'model_name', 'root_dir', 'seed', 'n_clients', 'batch', 'iters',
                  'local_epochs', 'eval_every', 'patience', 'min_delta', 'min_train_rounds',
                  'max_new_tokens', 'gradient_checkpointing')
        return dict(recipe=subflot_config(self.args),
                    benchmark={k: getattr(self.args, k, None) for k in fields},
                    units=dict(zip(self.units, self.costs)),
                    llm_budget_denominator=self.llm_params, client_budgets=self.budgets,
                    full_vlm_params=sum(p.numel() for p in self.gpu_models[0].hf_model.parameters()),
                    projector_params=sum(self.server_adapter[k].numel() for k in self.projector_keys),
                    tie_orders=self.tie_orders)

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, prepared_round=self.prepared_round,
                     client_round=list(self.client_round), selected=copy.deepcopy(self.selected),
                     last_trained_selected=copy.deepcopy(self.last_trained_selected),
                     history_states=[dict(s) for s in self.history_states],
                     budgets=list(self.budgets), selection_scores=copy.deepcopy(self.selection_scores),
                     initial_download_bytes=self.initial_download_bytes,
                     initial_server_seconds=self.initial_server_seconds)
        return state

    def validate_training_state(self, state):
        super().validate_training_state(state)
        count = state.get('completed_rounds')
        n = self.args.n_clients
        if (type(count) is not int or not 0 <= count <= self.args.iters
                or state.get('prepared_round') != count - 1 or state.get('client_round') != [count - 1] * n
                or state.get('budgets') != self.budgets
                or any(len(state.get(k, [])) != n for k in ('selected', 'last_trained_selected', 'history_states'))
                or any(x is not None for x in state['schedulers'])
                or any(o['state'] for o in state['optimizers'])):
            raise ValueError('Invalid SubFLOT selection/round/stateless SGD checkpoint')
        for field in ('selected', 'last_trained_selected'):
            for cid, units in enumerate(state[field]):
                if (len(set(units)) != len(units) or not set(units) <= set(self.units)
                        or (not units and (field == 'selected' or count))
                        or sum(self.costs[self.units.index(u)] for u in units) > self.budgets[cid]):
                    raise ValueError('Invalid SubFLOT module budget checkpoint')
        for cid, history in enumerate(state['history_states']):
            self._validate_sparse(history, state['last_trained_selected'][cid], projector=False)
        for cid, optimizer in enumerate(state['optimizers']):
            groups = optimizer['param_groups']
            used = sum(self.costs[self.units.index(u)] for u in state['last_trained_selected'][cid])
            mu = self.args.subflot_mu * (1 - used / self.llm_params if self.args.subflot_dynamic_mu else 1.) if count else 0.
            lr = self.args.lr * self.args.subflot_lr_decay ** max(0, count - 1)
            if len(groups) != 1 or groups[0].get('lr') != lr or groups[0].get('mu') != mu:
                raise ValueError('Invalid SubFLOT SAR optimizer configuration')
        scores = state.get('selection_scores', {})
        if set(scores) != set(range(n)) or any(len(row) != len(self.units)
                or any(not math.isfinite(s) or s < 0 for s in row) for row in scores.values()):
            raise ValueError('Invalid SubFLOT OT score checkpoint')
        if type(state.get('initial_download_bytes')) is not int or state['initial_download_bytes'] < 0:
            raise ValueError('Invalid SubFLOT initial communication counter')

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        for cid, selected in enumerate(state['selected']):
            self._validate_sparse(self.client_adapters[cid], selected, projector=True)
        for key in ('completed_rounds', 'prepared_round', 'client_round', 'selected',
                    'last_trained_selected', 'selection_scores', 'initial_download_bytes', 'initial_server_seconds'):
            setattr(self, key, copy.deepcopy(state[key]))
        self.history_states = [dict(s) for s in state['history_states']]
