"""Selective Layer FT: gradient-based client-specific block selection.

The historical CLI identifier remains lastkblocks. See docs/CLIP_Selective_Layer_FT.md
for the frozen-text BiomedCLIP adaptation and fixes to the released implementation.
"""
import copy
import math
import time
from contextlib import nullcontext

import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test
from util.common.layer_selection import choose_layers


class lastkblocks(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        self.visible = [i for i, w in enumerate(self.client_weight) if w > 0]
        self.num_blocks = self.server_model.num_blocks
        self.budgets = [int(args.last_k)] * args.n_clients
        explicit = getattr(args, 'sel_client_budgets', None)
        if explicit is not None:
            if len(explicit) != args.n_clients:
                raise ValueError('sel_client_budgets must specify one budget per client, including held-out slot')
            self.budgets = list(explicit)
        if any(type(k) is not int or not 1 <= k <= self.num_blocks for k in self.budgets):
            raise ValueError('layer budgets must be between 1 and the number of visual blocks')
        self.block_names = [
            [name for name, _ in self.server_model.named_parameters()
             if name.startswith(f'visual.trunk.blocks.{idx}.')] for idx in range(self.num_blocks)]
        if any(not names for names in self.block_names):
            raise ValueError('expected original visual Transformer block parameters')
        self.selected = [list(range(k)) if cid in self.visible else []
                         for cid, k in enumerate(self.budgets)]
        for cid, model in enumerate(self.client_model):
            model.select_blocks(self.selected[cid] if cid in self.visible else [])
        self.server_model.select_blocks([])
        # As in the reference, the optimizer owns the candidate parameters; only
        # selected blocks have gradients during SGD. No momentum state exists.
        self.optimizers = [torch.optim.SGD(m.visual.trunk.blocks.parameters(), lr=args.lr)
                           for m in self.client_model]
        self.loss_fun = nn.CrossEntropyLoss()
        self.sample_counts = [0] * args.n_clients
        self.completed_rounds = 0
        self.prepared_round = -1
        self.trained_rounds = [-1] * args.n_clients
        self.last_selection_round = -1
        self.last_scores = {}
        self.probe_stats = {}
        self.last_payload_bytes = [dict(upload=0, download=0) for _ in self.client_model]
        self.last_updated_blocks = []

    @staticmethod
    def _prepare_loader(loader):
        if loader is None:
            return
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            # Official CLIP preprocessing geometry; keep the required
            # BiomedCLIP normalization for the common pretrained backbone.
            dataset.transform = transforms.Compose([
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224), transforms.ToTensor(),
                transforms.Normalize((.48145466, .4578275, .40821073),
                                     (.26862954, .26130258, .27577711)),
            ])

    def attach_train_loaders(self, loaders):
        if len(loaders) != len(self.client_model):
            raise ValueError('one training loader slot per client is required')
        for cid in self.visible:
            loader = loaders[cid]
            if loader is None or len(loader.dataset) == 0:
                raise ValueError('visible clients need non-empty training sets')
            self.sample_counts[cid] = len(loader.dataset)
            self._prepare_loader(loader)
        total = sum(self.sample_counts)
        self.client_weight = [n / total for n in self.sample_counts]
        self.args.sel_train_sample_counts = list(self.sample_counts)

    def attach_eval_loaders(self, val_loaders, test_loaders):
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def _probe(self, cid, loader):
        model = self.client_model[cid]
        previous = tuple(model.selected_blocks)
        was_training = model.training
        model.select_blocks(range(self.num_blocks))
        model.train()
        scores = torch.zeros(self.num_blocks, dtype=torch.float64)
        batches, samples = 0, 0
        try:
            for images, labels in loader:
                if self.args.sel_batch > 0 and batches >= self.args.sel_batch:
                    break
                # Each batch gradient is independent, per the paper's
                # stochastic-gradient score. No model or optimizer update.
                model.zero_grad(set_to_none=True)
                images, labels = images.to(self.args.device).float(), labels.to(self.args.device).long()
                with clip_autocast(self.args.device):
                    logits = model(images)
                loss = self.loss_fun(logits.float(), labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite selective-layer probe loss')
                loss.backward()
                for idx, block in enumerate(model.visual.trunk.blocks):
                    value = sum((p.grad.detach().float().square().sum()
                                 for p in block.parameters() if p.grad is not None),
                                torch.zeros((), device=self.args.device))
                    scores[idx] += value.double().cpu()
                batches += 1
                samples += len(labels)
        finally:
            model.zero_grad(set_to_none=True)
            model.select_blocks(previous)
            model.train(was_training)
        if batches == 0 or not torch.isfinite(scores).all():
            raise ValueError('layer probing requires finite scores from training batches')
        return scores.float().tolist(), dict(batches=batches, samples=samples)

    def prepare_round(self, round_idx, train_loaders, tracker=None):
        if round_idx != self.completed_rounds or not all(self.sample_counts[c] for c in self.visible):
            raise ValueError('attach train loaders and prepare the next uncompleted round')
        if self.prepared_round == round_idx:
            return
        self.probe_stats = {}
        do_select = self.last_selection_round < 0 or (
            self.args.sel_gap != -1 and round_idx % self.args.sel_gap == 0)
        if do_select:
            rows = []
            for cid in self.visible:
                started = time.monotonic()
                bracket = tracker.track_client_cuda(cid, self.args.device) if tracker is not None else nullcontext()
                with bracket:
                    row, stats = self._probe(cid, train_loaders[cid])
                stats['seconds'] = time.monotonic() - started
                self.probe_stats[cid] = stats
                self.last_scores[cid] = row
                rows.append(row)
            choices = choose_layers(rows, [self.budgets[c] for c in self.visible], self.args.sel_balance)
            for cid, blocks in zip(self.visible, choices):
                self.selected[cid] = blocks
            self.last_selection_round = round_idx
        for cid in self.visible:
            self.client_model[cid].select_blocks(self.selected[cid])
            rate = self.args.lr * self.args.sel_lr_decay ** (round_idx // self.args.sel_lr_decay_step)
            for group in self.optimizers[cid].param_groups:
                group['lr'] = rate
        self.prepared_round = round_idx

    def client_train(self, c_idx, dataloader, round):
        if c_idx not in self.visible or round != self.prepared_round or round != self.completed_rounds:
            raise ValueError('prepare this round before training visible clients')
        model, optimizer = self.client_model[c_idx], self.optimizers[c_idx]
        model.train()
        total, correct, batches, samples = 0., 0, 0, 0
        for images, labels in dataloader:
            images, labels = images.to(self.args.device).float(), labels.to(self.args.device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(self.args.device):
                logits = model(images)
            loss = self.loss_fun(logits.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite selective-layer training loss')
            loss.backward()
            # The release clears gradients before step; follow paper Eq. 3
            # and step first so subsequent batches see the locally updated model.
            optimizer.step()
            total += loss.item()
            correct += (logits.detach().argmax(1) == labels).sum().item()
            samples += len(labels)
            batches += 1
        optimizer.zero_grad(set_to_none=True)
        if not batches:
            raise ValueError('local epoch contains no batches')
        self.trained_rounds[c_idx] = round
        loss = total / batches
        return loss, correct / samples, dict(
            classification_loss=loss, total_loss=loss,
            learning_rate=optimizer.param_groups[0]['lr'],
            selected_blocks=len(self.selected[c_idx]), trained_samples=samples)

    @torch.no_grad()
    def server_aggre(self):
        if self.prepared_round != self.completed_rounds or any(
                self.trained_rounds[c] != self.completed_rounds for c in self.visible):
            raise RuntimeError('all visible clients must complete this round before aggregation')
        params = dict(self.server_model.named_parameters())
        local = [dict(m.named_parameters()) for m in self.client_model]
        updated = sorted(set(k for c in self.visible for k in self.selected[c]))
        for k in updated:
            clients = [c for c in self.visible if k in self.selected[c]]
            denominator = sum(self.sample_counts[c] for c in clients)
            for name in self.block_names[k]:
                averaged = torch.zeros_like(params[name])
                for c in clients:
                    averaged.add_(local[c][name], alpha=self.sample_counts[c] / denominator)
                params[name].copy_(averaged)
        # Every client needs all changed blocks for its next forward/probe, even
        # when it did not train those blocks. Frozen class buffers stay local.
        download = sum(params[n].numel() * params[n].element_size()
                       for k in updated for n in self.block_names[k])
        payloads = [dict(upload=0, download=0) for _ in self.client_model]
        reselected = self.last_selection_round == self.completed_rounds
        for cid in self.visible:
            for k in updated:
                for name in self.block_names[k]:
                    local[cid][name].copy_(params[name])
            upload = sum(local[cid][n].numel() * local[cid][n].element_size()
                         for k in self.selected[cid] for n in self.block_names[k])
            payloads[cid] = dict(
                upload=upload + (4 * self.num_blocks if reselected else 0),
                download=download + (8 * len(self.selected[cid]) if reselected else 0))
        self.last_payload_bytes = payloads
        self.last_updated_blocks = updated
        self.completed_rounds += 1

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)

    def clip_efficiency_payload(self, client_id):
        return self.last_payload_bytes[client_id]

    def clip_round_record(self):
        return dict(round=self.completed_rounds, selected_blocks=copy.deepcopy(self.selected),
                    budgets=list(self.budgets), scores=copy.deepcopy(self.last_scores),
                    last_selection_round=self.last_selection_round + 1,
                    probe=copy.deepcopy(self.probe_stats),
                    updated_blocks=list(self.last_updated_blocks),
                    payload_bytes=copy.deepcopy(self.last_payload_bytes))

    def clip_checkpoint_state_dict(self):
        return dict(version=1, completed_rounds=self.completed_rounds,
                    prepared_round=self.prepared_round, trained_rounds=list(self.trained_rounds),
                    selected=copy.deepcopy(self.selected), budgets=list(self.budgets),
                    sample_counts=list(self.sample_counts), last_selection_round=self.last_selection_round,
                    last_scores=copy.deepcopy(self.last_scores), probe_stats=copy.deepcopy(self.probe_stats),
                    last_payload_bytes=copy.deepcopy(self.last_payload_bytes),
                    last_updated_blocks=list(self.last_updated_blocks))

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1 or state.get('budgets') != self.budgets or state.get('sample_counts') != self.sample_counts:
            raise ValueError('incompatible Selective Layer FT recipe, budgets or training counts')
        n = len(self.client_model)
        done, prepared = state.get('completed_rounds'), state.get('prepared_round')
        if type(done) is not int or done < 0 or type(prepared) is not int or not -1 <= prepared <= done:
            raise ValueError('invalid selective-layer round state')
        choices = state.get('selected')
        if not isinstance(choices, list) or len(choices) != n:
            raise ValueError('missing per-client layer selections')
        for cid, blocks in enumerate(choices):
            expected = self.budgets[cid] if cid in self.visible else 0
            if (not isinstance(blocks, list) or len(blocks) != expected
                    or len(set(blocks)) != len(blocks)
                    or any(type(k) is not int or not 0 <= k < self.num_blocks for k in blocks)):
                raise ValueError('invalid selected block indices or budget')
        for key in ('trained_rounds', 'last_payload_bytes'):
            if not isinstance(state.get(key), list) or len(state[key]) != n:
                raise ValueError(f'invalid {key}')
        if any(type(r) is not int or not -1 <= r <= done for r in state['trained_rounds']):
            raise ValueError('invalid client training round')
        last = state.get('last_selection_round')
        if type(last) is not int or not -1 <= last <= prepared:
            raise ValueError('invalid layer selection round')
        for payload in state['last_payload_bytes']:
            if not isinstance(payload, dict) or set(payload) != {'upload', 'download'} or any(
                    type(v) is not int or v < 0 for v in payload.values()):
                raise ValueError('invalid selective communication state')
        scores = state.get('last_scores')
        if not isinstance(scores, dict) or any(
                c not in self.visible or len(row) != self.num_blocks
                or any(not math.isfinite(v) or v < 0 for v in row) for c, row in scores.items()):
            raise ValueError('invalid layer importance state')
        if not isinstance(state.get('probe_stats'), dict) or not isinstance(state.get('last_updated_blocks'), list):
            raise ValueError('invalid layer probe/aggregation record')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for key in ('completed_rounds', 'prepared_round', 'trained_rounds', 'selected',
                    'last_selection_round', 'last_scores', 'probe_stats', 'last_payload_bytes',
                    'last_updated_blocks'):
            setattr(self, key, copy.deepcopy(state[key]))
        for cid, model in enumerate(self.client_model):
            model.select_blocks(self.selected[cid] if cid in self.visible else [])
