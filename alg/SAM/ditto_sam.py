"""Shared Ditto branch lifecycle and the Ditto–AdapterSAM specialization.

Follow ICML 2021 Algorithm 1 and the squared-L2 gradient in the original
TensorFlow implementation. Each client keeps independent optimizers and one
complete epoch per branch, with sample-weighted FedAvg for the upload branch.
Adapter uses AdamW/cosine; Prompt can use constant Adam or AdamW/cosine.
No public data or server distillation is used.
"""
import math
import time

import torch

from alg.SAM.fedavgadapter_sam import FedAvgAdapterSAM
from util.sam.protocol import cpu_snapshot, is_unified, optimizer_schedule_contract
from util.sam.metrics import segmentation_loss_contract
from util.sam.scheduling import validate_schedule_state


def ditto_proximal_loss(parameters, anchor, coefficient):
    """lambda/2 times the squared L2 sum, with a detached, fixed center."""
    if set(parameters) != set(anchor) or not parameters:
        raise ValueError('Ditto regularizes exactly the trainable branch tensors')
    return .5 * coefficient * sum(
        (parameter - anchor[name].detach()).square().sum()
        for name, parameter in parameters.items())


class DittoSAMMixin:
    """Two independent PEFT branches, shared by Adapter and Prompt Ditto."""
    has_private_params = True
    uses_persistent_optimizer = True
    requires_server_data = False
    client_parameter_copies = 2
    version = 'sam_ditto_mask0_adamw_cosine_v4'
    schedule_branches = ('upload', 'personal')

    def __init__(self, args, train_sizes):
        if not is_unified(args):
            raise ValueError('Ditto-SAM requires the unified output and evaluation recipe')
        if not math.isfinite(args.ditto_lambda) or args.ditto_lambda < 0:
            raise ValueError('ditto_lambda must be finite and non-negative')
        if not train_sizes or any(type(n) is not int or n < 1 for n in train_sizes.values()):
            raise ValueError('Ditto requires positive visible-client training image counts')
        super().__init__(args, train_sizes)
        self.train_sizes = dict(train_sizes)
        self.parameters = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self.personal_states = {c: cpu_snapshot(self.global_state) for c in train_sizes}
        self.personal_optimizer_states = {}
        self.branch_steps = {c: {'upload': 0, 'personal': 0} for c in train_sizes}
        self.branch_images = {c: {'upload': 0, 'personal': 0} for c in train_sizes}
        self.branch_seconds = {c: {'upload': 0., 'personal': 0.} for c in train_sizes}
        self.last_components = {}
        self.completed_rounds = 0
        self._trained = set()

    def _train_branch(self, client, loader, round_idx, branch):
        started = time.perf_counter()
        private = branch == 'personal'
        self._load(self.personal_states[client] if private else self.global_state)
        anchor = ({n: t.detach().to(self.device) for n, t in self.global_state.items()}
                  if private else None)
        optimizer = self.make_optimizer()
        states = self.personal_optimizer_states if private else self.optimizer_states
        if client in states:
            optimizer.load_state_dict(states[client])
        schedule = self._start_lr_schedule(client, loader, optimizer, branch)
        if loader.generator is not None:
            # Upload ordering matches the common SAM loop. Private ordering has
            # its own reproducible stream and does not consume another client's.
            seed = self.args.seed * 1_000_003 + (round_idx + 1) * 101 + client
            loader.generator.manual_seed(seed + (1_000_000_007 if private else 0))
        self.model.train()
        segmentation_sum = proximal_sum = 0.
        images_seen = updates = 0
        for images, labels in loader:
            images = images.to(self.device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(self.device, dtype=torch.float32, non_blocking=True)
            self.model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=False):
                segmentation = self.training_loss(self.model(images), labels)
                proximal = (ditto_proximal_loss(self.parameters, anchor, self.args.ditto_lambda)
                            if private else segmentation.new_zeros(()))
                loss = segmentation + proximal
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite Ditto {branch} loss')
            loss.backward()
            optimizer.step()
            if schedule is not None:
                schedule.step()
            count = len(images)
            segmentation_sum += float(segmentation.detach()) * count
            proximal_sum += float(proximal.detach()) * count
            images_seen += count
            updates += 1
        if images_seen != self.train_sizes[client]:
            raise ValueError(f'Ditto {branch} must visit every local training image once')
        self.model.zero_grad(set_to_none=True)
        states[client] = cpu_snapshot(optimizer.state_dict())
        self._finish_lr_schedule(client, schedule, branch)
        values = self._trainable_state()
        del optimizer, anchor
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        self.branch_steps[client][branch] += updates
        self.branch_images[client][branch] += images_seen
        self.branch_seconds[client][branch] += elapsed
        return values, {'segmentation': segmentation_sum / images_seen,
                        'weighted_proximal': proximal_sum / images_seen,
                        'total': (segmentation_sum + proximal_sum) / images_seen,
                        'images': images_seen, 'steps': updates, 'seconds': elapsed,
                        **self.learning_rate_state()[client][branch]}

    def client_train(self, client_id, loader, round_idx):
        if (client_id not in self.client_weights or client_id in self._trained
                or round_idx != self.completed_rounds):
            raise ValueError('Train each visible Ditto client exactly once in the current round')
        # Algorithm 1: upload from w^t, private from v_i^t; the private center
        # remains w^t, not the already-updated upload or next global model.
        upload, upload_stats = self._train_branch(client_id, loader, round_idx, 'upload')
        personal, personal_stats = self._train_branch(client_id, loader, round_idx, 'personal')
        self.personal_states[client_id] = personal
        self.collect_update(client_id, upload)
        self._trained.add(client_id)
        self.last_components[client_id] = {
            'upload_segmentation': upload_stats['segmentation'],
            'personal_segmentation': personal_stats['segmentation'],
            'personal_weighted_prox': personal_stats['weighted_proximal'],
            'personal_total': personal_stats['total'],
            'upload_steps': upload_stats['steps'], 'personal_steps': personal_stats['steps'],
            'branches': {'upload': upload_stats, 'personal': personal_stats}}
        self._load(upload)
        return upload_stats['total']

    def server_aggre(self):
        if self._trained != set(self.client_weights):
            raise RuntimeError('Ditto aggregation requires every visible client')
        super().server_aggre()
        self.completed_rounds += 1
        self._trained.clear()

    def personal_model(self, client_id):
        self._load(self.personal_states[client_id])
        return self.model

    def branch_activity(self):
        single = sum(t.numel() for t in self.global_state.values())
        return {'parameter_breakdown': {
                    'shared_global_parameters': single,
                    'private_parameters_per_client': single,
                    'client_total_trainable_parameters': 2 * single,
                    'inference_trainable_parameters': single,
                    'communicated_parameters_per_client_per_direction': single},
                'branch_training': {c: {'steps': dict(self.branch_steps[c]),
                                        'images': dict(self.branch_images[c]),
                                        'seconds': dict(self.branch_seconds[c])}
                                    for c in self.client_weights}}

    def contract(self):
        return {'version': self.version, 'method': self.args.alg,
                'train_sizes': self.train_sizes, 'client_weights': self.client_weights,
                'parameters': {n: list(p.shape) for n, p in self.parameters.items()},
                'branches': {'upload': 'global_state_after_broadcast', 'personal': 'personal_states_by_client'},
                'lambda': self.args.ditto_lambda, 'proximal': 'lambda/2 * squared_L2_sum',
                'center': 'detached_round_start_global', 'branch_epochs': 1,
                'optimizer': self._ditto_optimizer_contract(),
                **self._ditto_structure_contract(),
                'loss': segmentation_loss_contract(), 'batch': self.args.batch, 'seed': self.args.seed}

    def _ditto_optimizer_contract(self):
        return {'name': 'AdamW' if self.use_cosine_schedule else 'Adam',
                'lr': self.args.lr, 'betas': [.9, .999],
                'eps': 1e-8, 'weight_decay': self.args.weight_decay,
                'lifecycle': 'persistent_per_client_per_branch',
                'lr_schedule': optimizer_schedule_contract(self.args)}

    def _ditto_structure_contract(self):
        return {}

    def state_dict(self):
        if self._trained or self._aggregate is not None:
            raise RuntimeError('Ditto checkpoints require completed aggregation and broadcast')
        return {**super().state_dict(), 'contract': self.contract(),
                'personal_states': self.personal_states,
                'personal_optimizer_states': self.personal_optimizer_states,
                'branch_steps': self.branch_steps, 'branch_images': self.branch_images,
                'branch_seconds': self.branch_seconds, 'last_components': self.last_components,
                'completed_rounds': self.completed_rounds}

    def load_state_dict(self, state):
        if state.get('contract') != self.contract():
            raise ValueError('Incompatible Ditto scope, branch mapping, clients or optimizer recipe')
        clients = set(self.client_weights)
        rounds = state['completed_rounds']
        if type(rounds) is not int or rounds < 0:
            raise ValueError('Invalid Ditto round counter')
        for key in ('personal_states', 'branch_steps', 'branch_images', 'branch_seconds'):
            if set(state[key]) != clients:
                raise ValueError('Ditto checkpoint contains missing or held-out client state')
        expected_optimizers = clients if rounds else set()
        for key in ('optimizer_states', 'personal_optimizer_states'):
            if set(state[key]) != expected_optimizers:
                raise ValueError('Ditto checkpoint is missing a branch optimizer')
        for values in [state['global_state'], *state['personal_states'].values()]:
            if set(values) != set(self.parameters) or any(
                    t.shape != self.parameters[n].shape or t.dtype != torch.float32 for n, t in values.items()):
                raise ValueError('Invalid Ditto trainable parameter layout or precision')
        for client in clients:
            for key in ('branch_steps', 'branch_images', 'branch_seconds'):
                if set(state[key][client]) != {'upload', 'personal'}:
                    raise ValueError('Ditto branch counters are incomplete')
            for branch in ('upload', 'personal'):
                if state['branch_images'][client][branch] != rounds * self.train_sizes[client]:
                    raise ValueError('Ditto branch did not complete the saved local epochs')
                if rounds:
                    name = 'optimizer_states' if branch == 'upload' else 'personal_optimizer_states'
                    optimizer = state[name][client]
                    groups = optimizer['param_groups']
                    clock = state.get('lr_scheduler_states', {}).get(client, {}).get(branch)
                    expected_lr = (validate_schedule_state(clock, self.args.lr)
                                   if self.use_cosine_schedule else self.args.lr)
                    if self.use_cosine_schedule and clock['completed_steps'] != state['branch_steps'][client][branch]:
                        raise ValueError('Ditto scheduler and optimizer moments/steps do not match branch history')
                    if (len(groups) != 1 or len(groups[0]['params']) != len(self.optimizer_param_names)
                            or set(optimizer['state']) != set(groups[0]['params'])
                            or groups[0]['lr'] != expected_lr or tuple(groups[0]['betas']) != (.9, .999)
                            or groups[0]['eps'] != 1e-8 or groups[0]['weight_decay'] != self.args.weight_decay):
                        raise ValueError('Incomplete or incompatible Ditto branch optimizer')
                    for parameter_id, parameter_name in zip(groups[0]['params'], self.optimizer_param_names):
                        values = optimizer['state'][parameter_id]
                        if (int(values['step']) != state['branch_steps'][client][branch]
                                or values['exp_avg'].dtype != torch.float32
                                or values['exp_avg_sq'].dtype != torch.float32
                                or values['exp_avg'].shape != self.parameters[parameter_name].shape
                                or values['exp_avg_sq'].shape != self.parameters[parameter_name].shape):
                            raise ValueError('Ditto optimizer moments/steps do not match branch history')
        super().load_state_dict(cpu_snapshot(state))
        for key in ('personal_states', 'personal_optimizer_states', 'branch_steps', 'branch_images',
                    'branch_seconds', 'last_components'):
            setattr(self, key, cpu_snapshot(state[key]))
        self.completed_rounds = rounds
        self._trained.clear()
        self._aggregate = None


class DittoAdapterSAM(DittoSAMMixin, FedAvgAdapterSAM):
    default_hparams = {**FedAvgAdapterSAM.default_hparams, 'ditto_lambda': 1.}
    fingerprint_keys = (*FedAvgAdapterSAM.fingerprint_keys, 'ditto_lambda')

    def _ditto_structure_contract(self):
        return {'adapter_mlp_ratio': self.args.adapter_mlp_ratio,
                'adapter_scale': self.args.adapter_scale}
