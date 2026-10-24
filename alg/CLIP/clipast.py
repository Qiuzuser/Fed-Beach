"""FedAvg + CLIP-AST†: released dual-tower AST with a shared FL selection.

Source: uyzhang/CLIP-AST@7c73f39, main.py and configs/caltech101.yaml.
The reference is centralized. Sample-weighted score reduction and FedAvg,
per-client persistent stage-2 AdamW states, and a cosine horizon spanning the
federated local-update budget are explicitly our federated adaptation.
"""
import copy
import math
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torchvision import transforms

from network.CLIP.clip_ast import ast_objective, adaptive_scores, select_top_parameters
from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test


class clipast(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        self.visible = [cid for cid, w in enumerate(self.client_weight) if w > 0]
        if not hasattr(self.server_model, 'ast_blocks'):
            raise ValueError('CLIP-AST requires biomedclip_ast')
        self.teacher = copy.deepcopy(self.server_model).eval()
        self.teacher.requires_grad_(False)
        # Own all parameters, as in the release. Only selected tensors receive
        # gradients/state. Stable groups also permit resuming before reselection.
        self.optimizers = [self._optimizer(m) if cid in self.visible else None
                           for cid, m in enumerate(self.client_model)]
        self.schedulers = [None] * args.n_clients
        self.scheduler_step_unit = 'local optimizer update (persistent across rounds)'
        self.loss_fun = nn.CrossEntropyLoss()
        self.sample_counts = [0] * args.n_clients
        self.loader_lengths = [0] * args.n_clients
        self.selected_names = []
        self.selection_scores = {}
        self.selection_records = []
        self.selection_ready = False
        self.completed_rounds = 0
        self.prepared_round = -1
        self.local_epochs = [0] * args.n_clients
        self._attached = False

    def _optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=self.args.lr,
                                 betas=(.9, .999), eps=1e-4,
                                 weight_decay=self.args.weight_decay)

    @staticmethod
    def _prepare_loader(loader, training=False):
        if loader is None:
            return
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset.dataset = copy.copy(dataset.dataset)
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            geometry = [transforms.RandomResizedCrop(
                224, scale=(.5, 1.), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(.5)] if training else [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224)]
            dataset.transform = transforms.Compose([
                *geometry, transforms.ToTensor(),
                transforms.Normalize((.48145466, .4578275, .40821073),
                                     (.26862954, .26130258, .27577711))])

    def attach_train_loaders(self, loaders):
        if self._attached or len(loaders) != len(self.client_model):
            raise ValueError('attach one training loader slot per client exactly once')
        for cid in self.visible:
            if loaders[cid] is None or len(loaders[cid]) == 0 or len(loaders[cid].dataset) == 0:
                raise ValueError('every visible client needs training batches')
            self.sample_counts[cid] = len(loaders[cid].dataset)
            self.loader_lengths[cid] = len(loaders[cid])
            self._prepare_loader(loaders[cid], training=True)
            self.schedulers[cid] = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizers[cid], self.args.iters * self.args.wk_iters * len(loaders[cid]))
        self.client_weight = [n / sum(self.sample_counts) for n in self.sample_counts]
        self.args.ast_train_sample_counts = list(self.sample_counts)
        self.args.ast_loader_lengths = list(self.loader_lengths)
        self._attached = True

    def attach_eval_loaders(self, val_loaders, test_loaders):
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def _train_epoch(self, cid, loader, optimizer, scheduler):
        model = self.client_model[cid]
        model.train()
        self.teacher.eval()
        self.teacher.set_class_tokens(model.class_tokens)
        with torch.no_grad(), clip_autocast(self.args.device):
            reference_text = torch.nn.functional.normalize(
                self.teacher._encode_class_text().float(), dim=-1)
        stats = dict(classification_loss=0., image_consistency_loss=0.,
                     text_consistency_loss=0., logit_consistency_loss=0., total_loss=0.)
        batches, samples, correct = 0, 0, 0
        initial_lr = optimizer.param_groups[0]['lr']
        for images, labels in loader:
            images, labels = images.to(self.args.device).float(), labels.to(self.args.device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(self.args.device):
                image, text = model.normalized_features(images)
                with torch.no_grad():
                    reference_image = torch.nn.functional.normalize(
                        self.teacher._image_features(images).float(), dim=-1)
            # FP32 losses preserve the small KL signal with BF16 encoder compute.
            loss, logits, terms = ast_objective(
                image, text, reference_image, reference_text, labels,
                self.args.ast_image_weight, self.args.ast_text_weight, self.args.ast_logit_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite CLIP-AST objective')
            loss.backward()
            optimizer.step()
            scheduler.step()
            for key, value in terms.items():
                stats[key] += value.detach().item()
            stats['total_loss'] += loss.detach().item()
            correct += (logits.argmax(1) == labels).sum().item()
            samples += len(labels)
            batches += 1
        if not batches:
            raise ValueError('CLIP-AST requires non-empty local epochs')
        stats = {key: value / batches for key, value in stats.items()}
        stats.update(batches=batches, samples=samples, learning_rate=initial_lr,
                     learning_rate_end=optimizer.param_groups[0]['lr'])
        model.zero_grad(set_to_none=True)
        return stats['total_loss'], correct / samples, stats

    def _select(self, train_loaders, tracker):
        for cid in self.visible:
            model = self.client_model[cid]
            model.select_parameters(model.candidate_names)
            search_optimizer = self._optimizer(model)
            search_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                search_optimizer, self.args.ast_search_epochs * self.loader_lengths[cid])
            bracket = tracker.track_client_cuda(cid, self.args.device) if tracker is not None else nullcontext()
            with bracket:
                for epoch in range(self.args.ast_search_epochs):
                    started = time.monotonic()
                    loss, accuracy, stats = self._train_epoch(
                        cid, train_loaders[cid], search_optimizer, search_scheduler)
                    self.selection_records.append(dict(
                        client=cid, epoch=epoch + 1, seconds=time.monotonic() - started,
                        loss=loss, training_accuracy=accuracy, **stats))
                self.selection_scores[cid] = adaptive_scores(model, search_optimizer)
            # Stage 1 is only for selection; discard its weights and moments.
            self._reset_to_pretrained(model)
            del search_optimizer, search_scheduler
        averaged = {name: sum(self.client_weight[cid] * self.selection_scores[cid][name]
                              for cid in self.visible)
                    for name in self.server_model.candidate_names}
        self.selected_names = select_top_parameters(
            self.server_model.ast_blocks, averaged, self.args.ast_top_k)
        self.selection_ready = True
        self._apply_selection()
        # The release invokes main twice, resetting these seeds for stage 2.
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.args.seed)
        if tracker is not None:
            tracker.refresh_parameter_counts()
        count = sum(p.numel() for p in self.server_model.parameters() if p.requires_grad)
        print(f'[CLIP-AST] Selected {len(self.selected_names)} parameter tensors '
              f'across both towers ({count:,} trainable parameters); reset to pretrained weights.')

    def _reset_to_pretrained(self, model):
        # Preserve local class token buffers (COVIDXR has different label spaces).
        reference = dict(self.teacher.named_parameters())
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(reference[name])
        model.select_parameters([])

    def _apply_selection(self):
        self.server_model.select_parameters(self.selected_names)
        for cid, model in enumerate(self.client_model):
            model.select_parameters(self.selected_names if cid in self.visible else [])

    def prepare_round(self, round_idx, train_loaders, tracker=None):
        if not self._attached or round_idx != self.completed_rounds:
            raise ValueError('attach loaders and prepare the next uncompleted CLIP-AST round')
        if self.prepared_round == round_idx:
            return
        if not self.selection_ready:
            if round_idx != 0:
                raise ValueError('missing CLIP-AST selection state on resume')
            self._select(train_loaders, tracker)
        self.local_epochs = [0] * self.args.n_clients
        self.prepared_round = round_idx

    def client_train(self, c_idx, dataloader, round):
        if (c_idx not in self.visible or round != self.prepared_round or round != self.completed_rounds
                or not self.selection_ready or self.local_epochs[c_idx] >= self.args.wk_iters):
            raise ValueError('prepare the round and train only visible clients within their local epoch budget')
        result = self._train_epoch(c_idx, dataloader, self.optimizers[c_idx], self.schedulers[c_idx])
        self.local_epochs[c_idx] += 1
        return result

    def server_aggre(self):
        if (not self.selection_ready or self.prepared_round != self.completed_rounds
                or any(self.local_epochs[c] != self.args.wk_iters for c in self.visible)):
            raise ValueError('all visible clients must finish local training before FedAvg')
        server = dict(self.server_model.named_parameters())
        clients = {cid: dict(self.client_model[cid].named_parameters()) for cid in self.visible}
        with torch.no_grad():
            for name in self.selected_names:
                average = torch.zeros_like(server[name], dtype=torch.float32)
                for cid in self.visible:
                    average.add_(clients[cid][name].float(), alpha=self.client_weight[cid])
                server[name].copy_(average)
                for cid in self.visible:
                    clients[cid][name].copy_(server[name])
        self.completed_rounds += 1

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)

    def clip_efficiency_payload(self, client_id):
        params = dict(self.client_model[client_id].named_parameters())
        values = [params[name] for name in self.selected_names]
        # Charge the one-off selection exchange with the first training round.
        first = self.completed_rounds == 1
        return {'upload': [values, 4 * len(self.server_model.candidate_names) if first else 0],
                'download': [values, 8 * len(self.selected_names) if first else 0]}

    def clip_efficiency_memory_payload(self, client_id):
        return [self.teacher]

    def clip_efficiency_extra_parameters(self, client_id):
        return 0, sum(p.numel() for p in self.teacher.parameters())

    def clip_round_record(self):
        return {'round': self.completed_rounds, 'selected_names': self.selected_names,
                'selection': {'client_scores': self.selection_scores,
                              'client_training': self.selection_records,
                              'search_epochs_per_client': self.args.ast_search_epochs,
                              'candidate_params': sum(dict(self.server_model.named_parameters())[n].numel()
                                                      for n in self.server_model.candidate_names)}
                if self.completed_rounds == 1 else None,
                'local_optimizer_steps': [None if s is None else s.last_epoch for s in self.schedulers]}

    def clip_selection_summary(self):
        parameters = dict(self.server_model.named_parameters())
        return {
            'phases': 1 if self.selection_ready else 0,
            'extra_epochs_per_visible_client': self.args.ast_search_epochs,
            'candidate_params_per_client': sum(parameters[n].numel() for n in self.server_model.candidate_names),
            'selected_params_per_client': sum(parameters[n].numel() for n in self.selected_names),
            'total_search_optimizer_steps': sum(r['batches'] for r in self.selection_records),
            'total_search_samples_processed': sum(r['samples'] for r in self.selection_records),
            'total_search_training_seconds': sum(r['seconds'] for r in self.selection_records),
            'selection_upload_bytes': len(self.visible) * 4 * len(self.server_model.candidate_names),
            'selection_download_bytes': len(self.visible) * 8 * len(self.selected_names),
        }

    def clip_checkpoint_state_dict(self):
        return {'version': 1, 'sample_counts': self.sample_counts, 'loader_lengths': self.loader_lengths,
                'selection_ready': self.selection_ready, 'selected_names': self.selected_names,
                'selection_scores': self.selection_scores, 'selection_records': self.selection_records,
                'completed_rounds': self.completed_rounds, 'prepared_round': self.prepared_round,
                'local_epochs': self.local_epochs,
                'schedulers': [None if s is None else s.state_dict() for s in self.schedulers]}

    def validate_clip_checkpoint_state_dict(self, state):
        if (state.get('version') != 1 or state.get('sample_counts') != self.sample_counts
                or state.get('loader_lengths') != self.loader_lengths):
            raise ValueError('CLIP-AST client training split or loader lengths changed')
        rounds = state.get('completed_rounds')
        if type(rounds) is not int or not 0 <= rounds <= self.args.iters:
            raise ValueError('invalid CLIP-AST completed round count')
        if state.get('prepared_round') != rounds - 1:
            raise ValueError('CLIP-AST checkpoint must be taken between completed rounds')
        expected_epochs = [self.args.wk_iters if rounds and cid in self.visible else 0
                           for cid in range(self.args.n_clients)]
        if state.get('local_epochs') != expected_epochs:
            raise ValueError('invalid CLIP-AST completed local epoch counters')
        if type(state.get('selection_ready')) is not bool or (rounds > 0 and not state['selection_ready']):
            raise ValueError('missing CLIP-AST selection')
        if state['selection_ready']:
            rows = state.get('selection_scores', {})
            names = self.server_model.candidate_names
            if set(rows) != set(self.visible) or any(set(rows[c]) != set(names) for c in self.visible):
                raise ValueError('selection must use all and only visible clients')
            if any(not math.isfinite(v) or v <= 0 for row in rows.values() for v in row.values()):
                raise ValueError('invalid CLIP-AST selection scores')
            mean = {name: sum(self.client_weight[c] * rows[c][name] for c in self.visible) for name in names}
            expected = select_top_parameters(self.server_model.ast_blocks, mean, self.args.ast_top_k)
            if state.get('selected_names') != expected:
                raise ValueError('CLIP-AST selection disagrees with saved source-client scores')
            records = state.get('selection_records')
            expected_records = {(cid, epoch + 1) for cid in self.visible
                                for epoch in range(self.args.ast_search_epochs)}
            if (not isinstance(records, list) or len(records) != len(expected_records)
                    or {(r['client'], r['epoch']) for r in records} != expected_records
                    or any(r['batches'] != self.loader_lengths[r['client']]
                           or not math.isfinite(r['seconds']) or r['seconds'] < 0 for r in records)):
                raise ValueError('missing or invalid CLIP-AST search cost records')
        elif state.get('selected_names') != [] or state.get('selection_scores') != {}:
            raise ValueError('unexpected CLIP-AST selection state')
        saved = state.get('schedulers')
        if not isinstance(saved, list) or len(saved) != len(self.schedulers):
            raise ValueError('missing CLIP-AST scheduler states')
        for cid, (scheduler, item) in enumerate(zip(self.schedulers, saved)):
            if scheduler is None:
                if item is not None:
                    raise ValueError('held-out client cannot have a scheduler')
                continue
            if not isinstance(item, dict) or any(item.get(k) != scheduler.state_dict()[k]
                                                for k in ('T_max', 'eta_min', 'base_lrs')):
                raise ValueError('CLIP-AST schedule changed')
            if item.get('last_epoch') != rounds * self.args.wk_iters * self.loader_lengths[cid]:
                raise ValueError('CLIP-AST scheduler steps disagree with completed rounds')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for key in ('selection_ready', 'selected_names', 'selection_scores', 'selection_records',
                    'completed_rounds', 'prepared_round', 'local_epochs'):
            setattr(self, key, copy.deepcopy(state[key]))
        self._apply_selection()
        for scheduler, saved in zip(self.schedulers, state['schedulers']):
            if scheduler is not None:
                scheduler.load_state_dict(saved)
