"""FedSDAF adapted to prompt-free binary SAM segmentation.

Shared single-adapter student and private KIA student alternate on each batch,
with a detached opposite teacher (official train.py lines 100--144). Only the
shared bottlenecks enter sample-weighted FedAvg. Private bottlenecks AND their
LN/MHSA interaction stay local. G/U require only the global shared state.
"""
import math
import time

import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_fedsdaf import (inject_sam_fedsdaf, fedsdaf_parameter_groups,
                                   kia_modules, set_fedsdaf_mode)
from util.sam.protocol import cpu_snapshot, is_unified
from util.sam.scheduling import validate_schedule_state


FED_SDAF_VERSION = 'sam_fedsdaf_kia_bottleneck_mhsa_bkd_v2'


def bernoulli_distillation(student, teacher, temperature=1.):
    """Mean KL(Bernoulli(teacher/T) || Bernoulli(student/T)) * T^2.

Unlike a softmax over a single mask channel, this has meaningful gradients.
Log-sigmoid keeps both classes finite for large logits. Teacher is detached.
"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Distillation temperature must be finite and positive')
    if student.shape != teacher.shape:
        raise ValueError('Distillation logits must have matching shapes')
    s, t = student.float() / temperature, teacher.detach().float() / temperature
    p = t.sigmoid()
    return (p * (F.logsigmoid(t) - F.logsigmoid(s))
            + (1 - p) * (F.logsigmoid(-t) - F.logsigmoid(-s))).mean() * temperature**2


class FedSDAFSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': .1, 'adapter_mlp_ratio': .25,
                       'adapter_scale': .5, 'adapter_pos_weight': 1.,
                       'sdaf_kd_weight': 1., 'sdaf_temperature': 1., 'sdaf_heads': 8}
    fingerprint_keys = ('adapter_mlp_ratio', 'adapter_scale', 'sdaf_kd_weight',
                        'sdaf_temperature', 'sdaf_heads')
    has_private_params = True
    uses_persistent_optimizer = True
    requires_server_data = False
    schedule_branches = ('shared', 'personal')

    def __init__(self, args, train_sizes):
        if not is_unified(args) or args.selection_policy != 'objective':
            raise ValueError('FedSDAF-SAM requires unified training and G_val selection')
        if not train_sizes or any(type(n) is not int or n < 1 for n in train_sizes.values()):
            raise ValueError('FedSDAF needs positive visible training image counts')
        if not math.isfinite(args.sdaf_kd_weight) or args.sdaf_kd_weight < 0:
            raise ValueError('FedSDAF KD weight must be finite and non-negative')
        if not math.isfinite(args.sdaf_temperature) or args.sdaf_temperature <= 0:
            raise ValueError('FedSDAF temperature must be finite and positive')
        super().__init__(args, train_sizes)
        self.train_sizes = dict(train_sizes)
        self.shared_parameters, self.private_parameters = fedsdaf_parameter_groups(self.model)
        self.optimizer_param_names = list(self.shared_parameters)
        self.private_optimizer_param_names = list(self.private_parameters)
        initial = self.global_state
        self.global_state = {n: initial[n] for n in self.shared_parameters}
        self.personal_states = {c: {n: initial[n].clone() for n in self.private_parameters}
                                for c in train_sizes}
        self.personal_optimizer_states = {}
        self.branch_steps = {c: dict.fromkeys(self.schedule_branches, 0) for c in train_sizes}
        self.branch_images = {c: dict.fromkeys(self.schedule_branches, 0) for c in train_sizes}
        self.client_seconds = dict.fromkeys(train_sizes, 0.)
        self.last_components = {}
        self.completed_rounds = 0
        self._trained = set()

    def build_model(self, args):
        return inject_sam_fedsdaf(super().build_model(args), args.adapter_mlp_ratio,
                                 args.adapter_scale, args.sdaf_heads)

    def _mode(self, mode, update=None):
        self.model.eval()  # Frozen pretrained modules always stay in eval.
        set_fedsdaf_mode(self.model, mode)
        for module in kia_modules(self.model):
            module.train(update is not None)
        for group, parameters in (('shared', self.shared_parameters), ('personal', self.private_parameters)):
            for p in parameters.values():
                p.requires_grad_(update is None or update == group)

    def make_optimizer(self, branch='shared'):
        parameters = self.shared_parameters if branch == 'shared' else self.private_parameters
        if branch not in self.schedule_branches:
            raise ValueError('Unknown FedSDAF optimizer branch')
        return torch.optim.AdamW(list(parameters.values()), lr=self.args.lr,
                                 betas=(.9, .999), eps=1e-8, weight_decay=self.args.weight_decay)

    @staticmethod
    def _snapshot(parameters):
        return {n: p.detach().to(device='cpu', copy=True) for n, p in parameters.items()}

    def load_client(self, client_id):
        if client_id not in self.client_weights:
            raise ValueError('FedSDAF has no private state for unseen clients')
        self._load(self.global_state)
        self._load(self.personal_states[client_id])
        self._mode('personal')

    def _student_step(self, images, labels, branch, optimizer, schedule):
        mode = 'global' if branch == 'shared' else 'personal'
        self.model.zero_grad(set_to_none=True)
        self._mode('personal' if branch == 'shared' else 'global')
        with torch.no_grad():
            teacher = self.model(images)
        self._mode(mode, update=branch)
        student = self.model(images)
        segmentation = self.segmentation_loss(student, labels)
        kl = bernoulli_distillation(student, teacher, self.args.sdaf_temperature)
        loss = segmentation + self.args.sdaf_kd_weight * kl
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite FedSDAF {branch} loss')
        loss.backward()
        optimizer.step()
        schedule.step()
        return float(segmentation.detach()), float(kl.detach()), float(loss.detach())

    def client_train(self, client_id, loader, round_idx):
        if (client_id not in self.client_weights or client_id in self._trained
                or round_idx != self.completed_rounds):
            raise ValueError('Train each visible FedSDAF client exactly once per round')
        started = time.perf_counter()
        self.load_client(client_id)
        optimizers = {b: self.make_optimizer(b) for b in self.schedule_branches}
        stores = {'shared': self.optimizer_states, 'personal': self.personal_optimizer_states}
        schedules = {}
        for branch, optimizer in optimizers.items():
            if client_id in stores[branch]:
                optimizer.load_state_dict(stores[branch][client_id])
            schedules[branch] = self._start_lr_schedule(client_id, loader, optimizer, branch)
        sums = {b: [0., 0., 0.] for b in self.schedule_branches}
        images_seen = steps = 0
        try:
            for images, labels in loader:
                images = images.to(device=self.device, dtype=torch.float32, non_blocking=True)
                labels = labels.to(device=self.device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    # The private teacher is detached, then the UPDATED shared
                    # student becomes teacher for the private update on this batch.
                    for branch in self.schedule_branches:
                        values = self._student_step(images, labels, branch,
                                                    optimizers[branch], schedules[branch])
                        sums[branch] = [a + v * len(images) for a, v in zip(sums[branch], values)]
                images_seen += len(images)
                steps += 1
            if images_seen != self.train_sizes[client_id]:
                raise ValueError('FedSDAF must visit every local training image once per round')
            for branch in self.schedule_branches:
                stores[branch][client_id] = cpu_snapshot(optimizers[branch].state_dict())
                self._finish_lr_schedule(client_id, schedules[branch], branch)
                self.branch_steps[client_id][branch] += steps
                self.branch_images[client_id][branch] += images_seen
            self.personal_states[client_id] = self._snapshot(self.private_parameters)
            self.collect_update(client_id, self._snapshot(self.shared_parameters))
            self._trained.add(client_id)
        finally:
            self.model.zero_grad(set_to_none=True)
            self._mode('personal')
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        self.client_seconds[client_id] += elapsed
        self.last_components[client_id] = {
            branch: dict(zip(('segmentation', 'kl_teacher_to_student', 'total'),
                             [v / images_seen for v in sums[branch]])) for branch in self.schedule_branches}
        self.last_components[client_id].update(images=images_seen, steps_per_branch=steps,
                                               forward_passes=4 * steps, seconds=elapsed)
        return sum(sums[b][2] for b in self.schedule_branches) / images_seen

    def collect_update(self, client_id, update):
        if set(update) != set(self.shared_parameters):
            raise ValueError('FedSDAF uploads invariant adapters only')
        super().collect_update(client_id, update)

    def server_aggre(self):
        if self._trained != set(self.client_weights):
            raise RuntimeError('FedSDAF aggregation requires every visible client')
        super().server_aggre()
        self.completed_rounds += 1
        self._trained.clear()
        self._mode('global')

    def global_model(self):
        self._load(self.global_state)
        self._mode('global')
        return self.model

    def personal_model(self, client_id):
        self.load_client(client_id)  # Broadcast shared + untouched local private.
        return self.model

    def branch_activity(self):
        shared = sum(p.numel() for p in self.shared_parameters.values())
        private = sum(p.numel() for p in self.private_parameters.values())
        interaction = sum(p.numel() for n, p in self.private_parameters.items() if '.aware_interaction.' in n)
        return {'parameter_breakdown': {
                    'shared_global_parameters': shared, 'private_parameters_per_client': private,
                    'client_total_trainable_parameters': shared + private,
                    'inference_trainable_parameters': shared,
                    'personal_inference_trainable_parameters': shared + private,
                    'interaction_parameters': interaction,
                    'bottleneck_parameters': shared + private - interaction,
                    'communicated_parameters_per_client_per_direction': shared},
                'branch_training': {c: {'steps': dict(self.branch_steps[c]),
                                        'images': dict(self.branch_images[c]),
                                        'seconds': self.client_seconds[c]}
                                    for c in self.client_weights}}

    def contract(self):
        return {'version': FED_SDAF_VERSION, 'train_sizes': self.train_sizes,
                'parameters': {b: {n: list(p.shape) for n, p in group.items()}
                               for b, group in (('shared', self.shared_parameters), ('personal', self.private_parameters))},
                'attention': '8_heads_two_tokens_per_position_in_private_bottleneck',
                'interaction': 'D_up(MHSA(LN([GELU(D_down(h)),D_down(h)]))[0])',
                'interaction_projection': 'reuse_private_bottleneck_down_and_up',
                'heads': self.args.sdaf_heads, 'ratio': self.args.adapter_mlp_ratio,
                'mlp_scale': self.args.adapter_scale, 'dual_mix': [.5, .5], 'global_mix': 1.,
                'kd_weight': self.args.sdaf_kd_weight, 'temperature': self.args.sdaf_temperature,
                'training': 'shared_then_personal_each_batch; detached_teacher; branch_specific_persistent_AdamW',
                'G_U': 'global_shared_only', 'P': 'broadcast_shared_plus_private_KIA',
                'selection': 'G_val', 'seed': self.args.seed, 'batch': self.args.batch}

    def state_dict(self):
        if self._trained or self._aggregate is not None:
            raise RuntimeError('FedSDAF checkpoints require completed aggregation and broadcast')
        return {**super().state_dict(), 'contract': self.contract(),
                'personal_states': self.personal_states,
                'personal_optimizer_states': self.personal_optimizer_states,
                'private_optimizer_param_names': self.private_optimizer_param_names,
                'branch_steps': self.branch_steps, 'branch_images': self.branch_images,
                'client_seconds': self.client_seconds, 'last_components': self.last_components,
                'completed_rounds': self.completed_rounds}

    def load_state_dict(self, state):
        if state.get('contract') != self.contract():
            raise ValueError('Incompatible FedSDAF structure, clients, losses or branch mapping')
        if state.get('private_optimizer_param_names') != self.private_optimizer_param_names:
            raise ValueError('Incompatible FedSDAF private optimizer mapping')
        clients, rounds = set(self.client_weights), state['completed_rounds']
        if type(rounds) is not int or not 0 <= rounds <= 200:
            raise ValueError('Invalid FedSDAF round counter')
        for key in ('personal_states', 'branch_steps', 'branch_images', 'client_seconds'):
            if set(state[key]) != clients:
                raise ValueError('Missing or unseen client in FedSDAF checkpoint')
        expected = clients if rounds else set()
        for key in ('optimizer_states', 'personal_optimizer_states', 'lr_scheduler_states'):
            if set(state[key]) != expected:
                raise ValueError('Missing FedSDAF branch optimizer or scheduler')
        groups = [(state['global_state'], self.shared_parameters)]
        groups += [(values, self.private_parameters) for values in state['personal_states'].values()]
        for values, parameters in groups:
            if set(values) != set(parameters) or any(
                    t.shape != parameters[n].shape or t.dtype != torch.float32 or not torch.isfinite(t).all()
                    for n, t in values.items()):
                raise ValueError('Invalid FedSDAF parameter shape, values or precision')
        for client in clients:
            for key in ('branch_steps', 'branch_images'):
                if set(state[key][client]) != set(self.schedule_branches):
                    raise ValueError('Incomplete FedSDAF branch counters')
            for branch, parameters in (('shared', self.shared_parameters), ('personal', self.private_parameters)):
                if state['branch_images'][client][branch] != rounds * self.train_sizes[client]:
                    raise ValueError('FedSDAF did not complete its saved local epochs')
                steps = state['branch_steps'][client][branch]
                if type(steps) is not int or steps < 0 or (not rounds and steps != 0):
                    raise ValueError('Invalid FedSDAF optimizer update counter')
                if not rounds:
                    continue
                clock = state['lr_scheduler_states'][client][branch]
                rate = validate_schedule_state(clock, self.args.lr)
                if clock['completed_steps'] != steps or steps != rounds * clock['steps_per_epoch']:
                    raise ValueError('FedSDAF scheduler and optimizer steps disagree')
                key = 'optimizer_states' if branch == 'shared' else 'personal_optimizer_states'
                opt = state[key][client]
                pg = opt['param_groups']
                if (len(pg) != 1 or len(pg[0]['params']) != len(parameters)
                        or set(opt['state']) != set(pg[0]['params']) or pg[0]['lr'] != rate
                        or tuple(pg[0]['betas']) != (.9, .999) or pg[0]['eps'] != 1e-8
                        or pg[0]['weight_decay'] != self.args.weight_decay):
                    raise ValueError('Invalid FedSDAF branch optimizer configuration')
                for index, p in zip(pg[0]['params'], parameters.values()):
                    values = opt['state'][index]
                    if float(values['step']) != steps or any(
                            values[k].dtype != torch.float32 or values[k].shape != p.shape
                            or not torch.isfinite(values[k]).all() for k in ('exp_avg', 'exp_avg_sq')):
                        raise ValueError('Invalid FedSDAF moments or update count')
        super().load_state_dict(state)
        for key in ('personal_states', 'personal_optimizer_states', 'branch_steps', 'branch_images',
                    'client_seconds', 'last_components', 'completed_rounds'):
            setattr(self, key, cpu_snapshot(state[key]))
        self.global_state = cpu_snapshot(state['global_state'])
        self._aggregate = None
        self._trained.clear()
        self.global_model()
