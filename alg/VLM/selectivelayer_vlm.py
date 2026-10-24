"""Selective Layer FT-LLaVA†: local gradient scores and joint binary selection.

Reference: hiyuchang/fed_sel_tune, strategy=pro. This is distinct from fixed
Surgical FT and personalized FedSelect. See docs/VLM_Selective_Layer_FT.md.
"""
import copy
from itertools import islice
import time

import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavglora_vlm import fedavglora_vlm, _cpu_snapshot
from alg.VLM.fedpego_vlm import _float_trainable, _restore_dtypes
from network.VLM.selective_vlm import (
    block_index, is_projector, select_blocks, training_mode,
    candidate_state, load_candidate_state,
)
from util.common.layer_selection import choose_layers
from util.vlm.training import eval_vlm


SELECTIVE_PROTOCOL = 'selective_layer_llava_joint_pro_original_blocks_v1'


def selective_config(args):
    return {
        'implementation': SELECTIVE_PROTOCOL,
        'reference': 'hiyuchang/fed_sel_tune@66f07d374cce65e3ba29bbd460e6b570efe2199f',
        'variant': 'strategy=pro, metric=diff adapted to causal VQA',
        'frozen': ['CLIP', 'LLM token embeddings', 'final RMSNorm', 'lm_head', 'unselected blocks'],
        'candidates': 'all original parameters inside Mistral Decoder Blocks, including block RMSNorms',
        'common': 'complete mm_projector, always trained and averaged; outside selection budget',
        'optimizer': 'torch.optim.SGD', 'lr': args.lr, 'momentum': 0., 'weight_decay': 0.,
        'max_grad_norm': None, 'warmup': 0,
        'lr_decay': args.sel_lr_decay, 'lr_decay_step': args.sel_lr_decay_step,
        'schedule': 'lr * decay ** (zero_based_round // decay_step); source default constant',
        'optimizer_state': 'stateless SGD; rebuilding per round is equivalent to source reuse',
        'layers': args.sel_layers, 'client_budgets': args.sel_client_budgets,
        'selection_gap': args.sel_gap, 'probe_batches': args.sel_batch, 'balance': args.sel_balance,
        'score': 'sum over independent train batches of squared L2 block-gradient norm; FP32 upload',
        'objective': 'max sum(score*x) - balance*sum_i<j,l (x_il-x_jl)^2; per-client block budgets',
        'solver': 'equivalent binary-disagreement MILP via SciPy/HiGHS; fill spare budget by local scores',
        'zero_balance': 'official CLI default 0 disables agreement penalty, yielding independent top-budget selection',
        'paper_QA_difference': 'paper Table4 LLaMA QA lr=2e-5, lambda=5; source defaults lr=.01, lambda=0',
        'source_fixes': ['clear gradients before each probe batch', 'SGD step before zero_grad',
                         'aggregate union, not only first client keys', 'budget fill stops at equality'],
        'paper_objective_difference': 'source sum of squared binary differences, not squared L1 norm in printed P1',
        'aggregation': 'per block sample-weighted over selecting clients; projector over all visible clients',
        'broadcast': 'union of updated blocks + full projector to every visible client',
        'G_P_U': 'same broadcast model; no private parameters, no target probing or selection',
        'precision': 'nonquantized BF16 weights/forward, FP32 SGD arithmetic and aggregation',
        'probe_cost': 'all candidate blocks need gradients; extra training-data pass, included in time/peak memory',
        'communication': 'selected weights up, union down; FP32 scores up and int64 chosen indices down',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def probe_layers(model, loader, max_batches=-1):
    previous = getattr(model, '_selected_decoder_blocks', ())
    layers = model.hf_model.model.layers
    training_mode(model, list(range(len(layers))))
    scores = torch.zeros(len(layers), dtype=torch.float64)
    samples, batches = 0, 0
    started = time.monotonic()
    try:
        for images, questions, answers in islice(loader, None if max_batches == -1 else max_batches):
            model.zero_grad(set_to_none=True)
            loss = model.forward_loss(images, questions, answers, model.input_device)
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Non-finite Selective Layer FT probe loss')
            loss.backward()
            for idx, layer in enumerate(layers):
                value = sum((p.grad.detach().float().square().sum()
                             for p in layer.parameters() if p.grad is not None),
                            torch.zeros((), device=model.input_device))
                scores[idx] += value.double().cpu()
            samples += len(questions)
            batches += 1
    finally:
        model.zero_grad(set_to_none=True)
        select_blocks(model, previous)
        model.hf_model.eval()
    scores = scores.float()
    if batches == 0 or not torch.isfinite(scores).all():
        raise ValueError('Selection needs finite scores from nonempty training batches')
    return scores.tolist(), dict(batches=batches, samples=samples, seconds=time.monotonic() - started)


def train_selected(model, loader, selected, optimizer):
    training_mode(model, selected)
    params = [p for g in optimizer.param_groups for p in g['params']]
    total, batches, samples = 0., 0, 0
    try:
        for images, questions, answers in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.forward_loss(images, questions, answers, model.input_device)
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Non-finite Selective Layer FT training loss')
            loss.backward()
            dtypes = _float_trainable(params)
            try:
                torch.nn.utils.clip_grad_norm_(params, float('inf'), error_if_nonfinite=True)
                optimizer.step()
            finally:
                _restore_dtypes(params, dtypes)
            total += loss.detach().item()
            samples += len(questions)
            batches += 1
    finally:
        model.zero_grad(set_to_none=True)
    if not batches:
        raise ValueError('Selective Layer FT requires a nonempty complete local epoch')
    return total / batches, dict(batches=batches, samples=samples, lr=optimizer.param_groups[0]['lr'])


class selectivelayer_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = SELECTIVE_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'selective'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('Selective Layer FT benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        self._init_selection()
        largest = max(self.global_private_parameter_counts(c)[0] for c in range(args.n_clients))
        print(f'[Selective] budgets={self.budgets}; largest SGD budget={largest / 1e6:.2f}M; '
              f'probe candidates={self._state_numel(self.server_adapter) / 1e6:.2f}M')

    def _init_selection(self):
        model = self.gpu_models[0]
        self.num_blocks = len(model.hf_model.model.layers)
        self.budgets = list(self.args.sel_client_budgets or [self.args.sel_layers] * self.args.n_clients)
        if (len(self.budgets) != self.args.n_clients
                or any(type(k) is not int or not 1 <= k <= self.num_blocks for k in self.budgets)):
            raise ValueError('One valid decoder-block budget per visible client is required')
        # Keep ONE full CPU global snapshot, not n_clients copies of 7B weights.
        # Only selected local uploads are stored transiently until aggregation.
        self.server_adapter = candidate_state(model)
        self.client_adapters = [{} for _ in range(self.args.n_clients)]
        self.block_keys = [[k for k in self.server_adapter if block_index(k) == i] for i in range(self.num_blocks)]
        self.projector_keys = [k for k in self.server_adapter if is_projector(k)]
        if any(not keys for keys in self.block_keys) or not self.projector_keys:
            raise ValueError('Expected original decoder blocks and full multimodal projector')
        self.selected = [list(range(b)) for b in self.budgets]
        self.completed_rounds, self.prepared_round, self.last_selection_round = 0, -1, -1
        self.client_round = [-1] * self.args.n_clients
        self.client_scheduler_states = [None] * self.args.n_clients
        self.last_scores, self.probe_stats, self.train_stats = {}, {}, {}
        self.updated_blocks = []
        self.last_payload = [dict(upload=0, download=0) for _ in self.budgets]

    def _make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.args.lr, momentum=0, weight_decay=0)

    def _keys_for(self, selected):
        return self.projector_keys + [key for idx in selected for key in self.block_keys[idx]]

    def prepare_round(self, round_idx, train_loaders):
        if round_idx != self.completed_rounds:
            raise ValueError('Prepare the next uncompleted Selective Layer FT round')
        if self.prepared_round == round_idx:
            return
        if (len(train_loaders) != self.args.n_clients
                or any(loader is None or len(loader) == 0
                       or len(loader.dataset) != self.args.train_sample_counts[c]
                       for c, loader in enumerate(train_loaders))):
            raise ValueError('Selection requires the unchanged visible-client training loaders')
        self.last_payload = [dict(upload=0, download=0) for _ in self.budgets]
        self.probe_stats, self.train_stats = {}, {}
        reselect = self.last_selection_round < 0 or (self.args.sel_gap != -1 and round_idx % self.args.sel_gap == 0)
        if reselect:
            rows = []
            for cid, loader in enumerate(train_loaders):
                gpu_id = cid % self.n_gpus
                with self.gpu_locks[gpu_id]:
                    devices = self._start_memory_tracking(gpu_id)
                    try:
                        model = self.gpu_models[gpu_id]
                        load_candidate_state(model, self.server_adapter)
                        row, stats = probe_layers(model, loader, self.args.sel_batch)
                    finally:
                        self._finish_memory_tracking(cid, devices)
                self.last_scores[cid], self.probe_stats[cid] = row, stats
                rows.append(row)
                with self._efficiency_lock:
                    self._upload_bytes += self.num_blocks * 4
                self.last_payload[cid]['upload'] += self.num_blocks * 4
            self.selected = choose_layers(rows, self.budgets, self.args.sel_balance)
            self.last_selection_round = round_idx
            for cid, chosen in enumerate(self.selected):
                with self._efficiency_lock:
                    self._download_bytes += len(chosen) * 8
                self.last_payload[cid]['download'] += len(chosen) * 8
        self.prepared_round = round_idx

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if (round_idx != self.completed_rounds or round_idx != self.prepared_round
                or self.client_round[cid] == round_idx):
            raise ValueError('Jointly select layers before exactly one client epoch per round')
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('Selective Layer FT requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            try:
                model = self.gpu_models[gpu_id]
                load_candidate_state(model, self.server_adapter)
                select_blocks(model, self.selected[cid])
                lr = self.args.lr * self.args.sel_lr_decay ** (round_idx // self.args.sel_lr_decay_step)
                opt = self._make_optimizer([p for p in model.parameters() if p.requires_grad])
                opt.param_groups[0]['lr'] = lr
                self.gpu_optimizers[gpu_id] = opt
                loss, stats = train_selected(model, dataloader, self.selected[cid], opt)
                self.client_adapters[cid] = model.trainable_state_dict()
                if self.client_adapters[cid].keys() != set(self._keys_for(self.selected[cid])):
                    raise ValueError('Selective Layer FT upload contains incorrect parameters')
                self.client_opt_states[cid] = _cpu_snapshot(opt.state_dict())
                self.train_stats[cid] = stats
                self.client_round[cid] = round_idx
                self._record_upload(cid)
                self.last_payload[cid]['upload'] += self.communication_upload_bytes(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return loss, 0.

    def server_aggre(self):
        if (self.prepared_round != self.completed_rounds
                or any(r != self.completed_rounds for r in self.client_round)):
            raise RuntimeError('Every visible client must complete this selective round before aggregation')
        updated = sorted(set(idx for selected in self.selected for idx in selected))
        counts = self.args.train_sample_counts
        new_global = dict(self.server_adapter)
        for key in self._keys_for(updated):
            idx = block_index(key)
            contributors = [cid for cid in range(self.args.n_clients) if idx is None or idx in self.selected[cid]]
            denominator = sum(counts[c] for c in contributors)
            original = self.server_adapter[key]
            averaged = torch.zeros_like(original, dtype=torch.float32)
            for cid in contributors:
                averaged.add_(self.client_adapters[cid][key].float(), alpha=counts[cid] / denominator)
            if not torch.isfinite(averaged).all():
                raise FloatingPointError('Non-finite Selective Layer FT aggregate')
            new_global[key] = averaged.to(original.dtype)
        self.server_adapter = new_global
        self.updated_blocks = updated
        # Logical broadcast to ALL clients, including layers each did not train.
        # Physical GPU copies load the complete synchronized state on demand.
        for cid in range(self.args.n_clients):
            self._record_download(cid)
            self.last_payload[cid]['download'] += self.communication_download_bytes(cid)
        self.client_adapters = [{} for _ in self.budgets]
        self.completed_rounds += 1

    def communication_upload_bytes(self, cid):
        return self._state_bytes(self.client_adapters[cid])

    def communication_download_bytes(self, cid):
        return sum(self.server_adapter[k].numel() * self.server_adapter[k].element_size()
                   for k in self._keys_for(self.updated_blocks))

    def global_private_parameter_counts(self, cid=0):
        return sum(self.server_adapter[k].numel() for k in self._keys_for(self.selected[cid])), 0

    def parameter_metrics(self, cid=0):
        active, _ = self.global_private_parameter_counts(cid)
        total = sum(p.numel() for p in self.gpu_models[0].hf_model.parameters())
        return dict(trainable_params=active, trainable_percentage=100. * active / total,
                    total_params=total, global_params=active, private_params=0)

    def efficiency_snapshot(self):
        state = super().efficiency_snapshot()
        # Heterogeneous budgets: deployment metric reports the largest client.
        cid = max(range(self.args.n_clients), key=lambda c: self.parameter_metrics(c)['trainable_params'])
        state.update(self.parameter_metrics(cid))
        state['probe_candidate_params'] = self._state_numel(self.server_adapter)
        state['client_trainable_params'] = [self.parameter_metrics(c)['trainable_params'] for c in range(self.args.n_clients)]
        return state

    def _evaluate(self, loader, gpu_id, max_samples):
        if self.prepared_round == self.completed_rounds:
            raise RuntimeError('Evaluate Selective Layer FT only after aggregation/broadcast')
        with self.gpu_locks[gpu_id]:
            model = self.gpu_models[gpu_id]
            load_candidate_state(model, self.server_adapter)
            select_blocks(model, [])
            return eval_vlm(model, loader, f'cuda:{gpu_id}', max_samples=max_samples,
                            max_new_tokens=self.args.max_new_tokens)

    def server_eval(self, dataloader, max_samples=None):
        return self._evaluate(dataloader, 0, max_samples)

    def client_eval(self, cid, dataloader, max_samples=None):
        return self._evaluate(dataloader, cid % self.n_gpus, max_samples)

    def server_adapter_state(self):
        # torch.save is synchronous; avoid a redundant 14GB CPU deepcopy.
        return dict(self.server_adapter)

    def client_adapter_state(self, cid):
        if self.client_adapters[cid]:
            raise ValueError('Checkpoint Selective Layer FT only after aggregation')
        return {}  # All clients reference the saved server state; no private weights.

    def load_server_adapter(self, state):
        expected = self.server_adapter
        if (state.keys() != expected.keys()
                or any(state[k].shape != v.shape for k, v in expected.items())):
            raise ValueError('Incompatible full Selective Layer FT candidate checkpoint')
        self.server_adapter = dict(state)

    def load_client_adapter(self, cid, state):
        if state != {}:
            raise ValueError('Selective Layer FT checkpoint cannot contain private client weights')
        self.client_adapters[cid] = {}

    def round_record(self):
        return dict(round=self.completed_rounds, selected_blocks=copy.deepcopy(self.selected),
                    budgets=list(self.budgets), last_selection_round=self.last_selection_round + 1,
                    scores=copy.deepcopy(self.last_scores), probe=copy.deepcopy(self.probe_stats),
                    train=copy.deepcopy(self.train_stats), updated_blocks=list(self.updated_blocks),
                    communication=copy.deepcopy(self.last_payload),
                    client_params=[self.parameter_metrics(c) for c in range(self.args.n_clients)])

    def training_state_dict(self):
        state = super().training_state_dict()
        state.update(completed_rounds=self.completed_rounds, prepared_round=self.prepared_round,
                     client_round=list(self.client_round), last_selection_round=self.last_selection_round,
                     selected=copy.deepcopy(self.selected), budgets=list(self.budgets),
                     last_scores=copy.deepcopy(self.last_scores), updated_blocks=list(self.updated_blocks))
        return state

    def validate_training_state(self, state):
        super().validate_training_state(state)
        count = state.get('completed_rounds')
        selected = state.get('selected', [])
        last = state.get('last_selection_round')
        if (not isinstance(count, int) or not 0 <= count <= self.args.iters
                or state.get('prepared_round') != count - 1
                or state.get('client_round') != [count - 1] * self.args.n_clients
                or state.get('budgets') != self.budgets or len(selected) != self.args.n_clients
                or not isinstance(last, int) or not -1 <= last < count
                or (count > 0 and last < 0)):
            raise ValueError('Invalid Selective Layer FT selection/round checkpoint')
        for chosen, budget in zip(selected, self.budgets):
            if (len(chosen) != budget or len(set(chosen)) != budget
                    or any(type(k) is not int or not 0 <= k < self.num_blocks for k in chosen)):
                raise ValueError('Invalid selected decoder blocks in checkpoint')
        # Some PyTorch SGD versions store momentum_buffer=None even with
        # momentum=0. Accept that empty representation, never real history.
        if (any(s is not None for s in state['schedulers'])
                or any(v != {} and (set(v) != {'momentum_buffer'}
                                    or v['momentum_buffer'] is not None)
                       for o in state['optimizers'] for v in o['state'].values())):
            raise ValueError('Selective Layer FT uses stateless SGD and a round-based lr rule')
        lr = self.args.lr * self.args.sel_lr_decay ** (max(0, count - 1) // self.args.sel_lr_decay_step)
        for optimizer in state['optimizers']:
            groups = optimizer['param_groups']
            if (len(groups) != 1 or groups[0]['lr'] != lr
                    or groups[0].get('momentum', 0) != 0
                    or groups[0].get('weight_decay', 0) != 0
                    or groups[0].get('nesterov', False)
                    or groups[0].get('maximize', False)):
                raise ValueError('Incompatible Selective Layer FT SGD configuration')
        updated = state.get('updated_blocks')
        if (not isinstance(updated, list) or len(set(updated)) != len(updated)
                or any(type(k) is not int or not 0 <= k < self.num_blocks for k in updated)
                or (count and set(updated) != {k for row in selected for k in row})):
            raise ValueError('Invalid broadcast layer union in checkpoint')
        scores = state.get('last_scores', {})
        if count and (set(scores) != set(range(self.args.n_clients)) or any(
                len(row) != self.num_blocks or not torch.isfinite(torch.tensor(row)).all()
                or any(v < 0 for v in row) for row in scores.values())):
            raise ValueError('Missing/invalid Selective Layer FT probe scores')

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state)
        for key in ('completed_rounds', 'prepared_round', 'client_round', 'last_selection_round',
                    'selected', 'last_scores', 'updated_blocks'):
            setattr(self, key, copy.deepcopy(state[key]))
