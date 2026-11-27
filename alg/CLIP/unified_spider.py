"""FedAvg + SPIDER-CLIP: visual-block adaptation with a fixed pretrained anchor."""
import hashlib
import math

import torch

from alg.CLIP.unified import UnifiedFederatedCLIP
from util.clip.protocol import cpu_snapshot, seed_for
from util.clip.spider import SpiderRestore, importance


class UnifiedSpiderCLIP(UnifiedFederatedCLIP):
    def __init__(self, args, train_sizes, model=None, identity=None):
        super().__init__(args, train_sizes, model, identity)
        expected=set(self.model.candidate_names)
        if self.has_classifier:expected.update(('classifier_head.weight','classifier_head.bias'))
        if args.alg != 'spiderclip' or set(self.parameters) != expected:
            raise ValueError('SPIDER trains original visual blocks and the shared classifier')
        self.visual_parameters={n:p for n,p in self.parameters.items() if n in self.model.candidate_names}
        self.anchor = {n:cpu_snapshot(self.shared[n]) for n in self.visual_parameters}
        digest = hashlib.sha256()
        for name, value in self.anchor.items():
            digest.update(name.encode()); digest.update(value.numpy().tobytes())
        self.anchor_sha256 = digest.hexdigest()
        self.general = {n: importance(t) for n, t in self.anchor.items()}
        self.gradient_sums = {c: {} for c in self.weights}
        self.last_statistics = {}
        self._local_active = False

    def client_train(self, client, loader, round_idx):
        if self._local_active or round_idx != self.completed_rounds or client in self._trained or client not in self.weights:
            raise ValueError('Train each visible SPIDER client once per communication round')
        self._local_active = True
        self.load_client(client)
        self.model.select_parameters(self.model.candidate_names)
        self.model.train()  # Native blocks stay in eval; parameter gradients remain enabled.
        torch.manual_seed(seed_for(self.args.seed, 'local_model', round_idx + 1, client))
        lr_first = self.learning_rate(client)
        optimizer = torch.optim.AdamW(list(self.parameters.values()), lr=lr_first,
                                     betas=(.9, .999), eps=1e-8, weight_decay=self.args.weight_decay)
        if client in self.optimizer_states:
            optimizer.load_state_dict(cpu_snapshot(self.optimizer_states[client]))
        if not math.isclose(optimizer.param_groups[0]['lr'],lr_first,rel_tol=1e-12):
            raise ValueError('SPIDER optimizer and cumulative scheduler state disagree')
        worker = SpiderRestore(self.visual_parameters, self.anchor, self.general, self.gradient_sums[client])
        totals = {}
        examples = updates = mask_total = mask_max = 0
        last_mask = {}
        for epoch in range(self.args.local_epochs):
            if hasattr(loader.dataset, 'set_epoch'):
                loader.dataset.set_epoch(round_idx + 1, epoch)
            if loader.generator is not None:
                loader.generator.manual_seed(seed_for(self.args.seed, 'shuffle', round_idx + 1, epoch, client))
            for images, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                images = images.to(self.device, dtype=torch.float32, non_blocking=True)
                labels = labels.to(self.device, dtype=torch.long, non_blocking=True)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    loss,components = self.model.training_objective(images,labels,self.args)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite SPIDER local classification loss')
                loss.backward()
                last_mask = worker.step(optimizer)
                self.steps[client] += 1
                for group in optimizer.param_groups:
                    group['lr'] = self.learning_rate(client)
                for key,value in components.items():
                    totals[key]=totals.get(key,0.)+float(value.detach())*len(labels)
                examples += len(labels); updates += 1
                mask_total += last_mask['nonzero_mask_parameters']
                mask_max = max(mask_max, last_mask['nonzero_mask_parameters'])
        if examples != self.train_sizes[client] * self.args.local_epochs:
            raise ValueError('SPIDER local epoch must visit every visible training image, including the tail batch')
        moment_steps = sorted({int(state['step']) for state in optimizer.state.values()})
        self.gradient_sums[client] = cpu_snapshot(worker.gradient_sum)
        self.optimizer_states[client] = cpu_snapshot(optimizer.state_dict())
        self.last_statistics[client] = {
            'round': round_idx + 1, 'updates': updates, 'cumulative_steps': self.steps[client],
            'mask_nonzero_mean': mask_total / updates, 'mask_nonzero_max': mask_max,
            'last_step': last_mask, 'optimizer_moment_steps': moment_steps,
            'gradient_sum_lifecycle': 'client_private_persistent_across_rounds'}
        self.model.zero_grad(set_to_none=True)
        del worker, optimizer
        update = self.trainable_state()
        if self._aggregate is None:
            self._aggregate = {n: t * self.weights[client] for n, t in update.items()}
        else:
            for name, value in update.items():
                self._aggregate[name].add_(value, alpha=self.weights[client])
        self._trained.add(client)
        self._local_active = False
        return {**{key:value/examples for key,value in totals.items()},
                'images': examples, 'updates': updates, 'skipped_singleton_samples': 0,
                'lr_first': lr_first, 'lr_next': self.learning_rate(client),
                'cumulative_steps': self.steps[client], 'spider': cpu_snapshot(self.last_statistics[client])}

    def round_record(self):
        return {'round': self.completed_rounds, 'method': 'spiderclip',
                'clients': cpu_snapshot(self.last_statistics)}

    def parameter_activity(self):
        count = sum(p.numel() for p in self.parameters.values())
        visual_count = sum(p.numel() for p in self.visual_parameters.values())
        return {'active_parameters': count, 'shared_active_parameters': count, 'private_active_parameters': 0,
                'candidate_parameters': count, 'candidate_tensors': len(self.parameters),
                'visual_candidate_parameters':visual_count,'classifier_parameters':count-visual_count,
                'cumulative_global_union': count if any(self.steps.values()) else 0,
                'clients': {c: {'active_parameters': count, 'active_mean': count if self.steps[c] else 0,
                                'active_max': count if self.steps[c] else 0,
                                'union': count if self.steps[c] else 0} for c in self.weights},
                'activity_definition': 'all_candidates_have_dense_gradients_and_AdamW_states; mask_is_post_step_restore',
                'mask_statistics': cpu_snapshot(self.last_statistics),
                'anchor_bytes': visual_count * 4, 'derived_general_importance_bytes': visual_count * 4,
                'private_gradient_sum_bytes': {c: sum(t.numel() * t.element_size() for t in state.values())
                                               for c, state in self.gradient_sums.items()},
                'optimizer_moment_bytes_per_active_client': count * 8,
                'persistent_optimizer_bytes_per_client':{c:sum(t.numel()*t.element_size() for s in v['state'].values()
                    for t in s.values()) for c,v in self.optimizer_states.items()},
                'probe_images': 0, 'teacher_forward_images': 0,
                'optimizer_lifecycle': 'persistent_per_client',
                'communication': 'dense_FP32_candidates; no_masks_gradients_or_moments_uploaded'}

    def contract(self):
        return {**super().contract(), 'spider_version': 'clip_vision_persistent_adamw_shared_head_v2',
                'candidate_blocks': self.model.candidate_blocks, 'optimizer_eps': 1e-8,
                'optimizer_lifecycle': 'persistent_per_client', 'gradient_sum_lifecycle': 'per_client_across_rounds',
                'classifier_policy':'fully_shared_AdamW_without_anchor_restore',
                'anchor': 'immutable_initial_pretrained', 'anchor_sha256': self.anchor_sha256,
                'importance_std': 'sample', 'constant_importance': .5, 'zero_importance': 0.,
                'selection': 'strict_specialized_gt_general; positive_mean_rescale_clamp_one'}

    def state_dict(self):
        if self._local_active:
            raise RuntimeError('SPIDER checkpoint requires completed local training and aggregation')
        return {**super().state_dict(), 'anchor': self.anchor, 'gradient_sums': self.gradient_sums,
                'last_statistics': self.last_statistics, 'auxiliary': self.model.auxiliary_state_dict()}

    def load_state_dict(self, state):
        # Validate before mutating live state. Derived importance is rebuilt from
        # the verified original anchor, never from the current global parameters.
        if state.get('contract') != self.contract():
            raise ValueError('Incompatible SPIDER scope, anchor, optimizer or scheduler checkpoint')
        self.validate_persistent_optimizer_states(state)
        rounds = state['completed_rounds']
        if not isinstance(rounds, int) or not 0 <= rounds <= self.args.rounds:
            raise ValueError('Invalid SPIDER completed rounds')
        for key in ('steps', 'gradient_sums', 'private', 'private_buffers'):
            if set(state[key]) != set(self.weights):
                raise ValueError('SPIDER checkpoint includes missing or held-out clients')
        for client in self.weights:
            if state['steps'][client] != rounds * self.epoch_steps[client] * self.args.local_epochs:
                raise ValueError('SPIDER cumulative scheduler steps disagree with completed rounds')
            if state['private'][client] or state['private_buffers'][client]:
                raise ValueError('SPIDER has no private inference parameters')
        if set(state['last_statistics']) != (set(self.weights) if rounds else set()):
            raise ValueError('SPIDER client statistics differ')
        self._validate_tensors(state['shared'])
        self._validate_tensors(state['anchor'],visual_only=True)
        for name, value in state['anchor'].items():
            if not torch.equal(value.cpu(), self.anchor[name]):
                raise ValueError('SPIDER pretrained anchor changed')
        for client, values in state['gradient_sums'].items():
            self._validate_tensors(values, empty_allowed=rounds == 0,visual_only=True)
        auxiliary = state['auxiliary']
        if (set(auxiliary) != {'text_features'} or
                not torch.equal(auxiliary['text_features'].cpu(), self.model.text_features.detach().cpu())):
            raise ValueError('SPIDER frozen text cache differs')
        super().load_state_dict(state)
        self.gradient_sums = cpu_snapshot(state['gradient_sums'])
        self.last_statistics = cpu_snapshot(state['last_statistics'])
        self.model.load_auxiliary_state_dict(auxiliary)
        self.model.select_parameters(self.model.candidate_names)
        self._local_active = False

    def _validate_tensors(self, values, empty_allowed=False,visual_only=False):
        if empty_allowed and not values:
            return
        if set(values) != set(self.visual_parameters if visual_only else self.parameters):
            raise ValueError('SPIDER candidate tensors differ')
        for name, value in values.items():
            if (value.shape != self.parameters[name].shape or value.dtype != torch.float32
                    or not torch.isfinite(value).all()):
                raise ValueError('Invalid SPIDER parameter shape, precision or value')
