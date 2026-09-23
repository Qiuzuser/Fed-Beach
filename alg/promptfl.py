"""PromptFL: frozen CLIP, shared text context, official SGD/warmup recipe.

Reference: PEILab-Federated-Learning/PromptFL, da401e7896d2df5e4a794a58f37d108c5d05237b.
Cosine time is adapted to each client's total local-epoch budget.
"""
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from util.modelsel import modelsel
from util.traineval import train, test


def _prompt_communication(server_model, models, client_weights):
    """Share only ctx. Class-dependent buffers and held-out models stay local."""
    if len(models) != len(client_weights):
        raise ValueError('models and client weights must have equal lengths')
    if (any(not math.isfinite(w) or w < 0 for w in client_weights)
            or not math.isclose(sum(client_weights), 1.0)):
        raise ValueError('client weights must be non-negative and sum to one')
    if {n for n, p in server_model.named_parameters() if p.requires_grad} != {'ctx'}:
        raise ValueError('PromptFL must train only text context vectors ctx')
    visible = [(w, model) for w, model in zip(client_weights, models) if w > 0]
    if any(not math.isclose(w, 1. / len(visible)) for w, _ in visible):
        raise ValueError('official PromptFL averages visible clients equally')
    with torch.no_grad():
        averaged = torch.zeros_like(server_model.ctx)
        for weight, model in visible:
            averaged.add_(model.ctx, alpha=weight)
        server_model.ctx.copy_(averaged)
        for _, model in visible:
            model.ctx.copy_(averaged)
    return server_model, models


class PromptWarmupCosineLR(optim.lr_scheduler.LRScheduler):
    """Dassl's 1-epoch constant warmup + cosine, WARMUP_RECOUNT=True.

    Advance once after a complete local epoch, not after a mini-batch or
    another client's training. The first epoch uses warmup_lr.
    """
    def __init__(self, optimizer, max_epochs, warmup_lr=1e-5):
        if max_epochs <= 0:
            raise ValueError('PromptFL needs a positive local-epoch budget')
        self.max_epochs = max_epochs
        self.warmup_lr = warmup_lr
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch == 0:
            return [self.warmup_lr for _ in self.base_lrs]
        cosine_epoch = self.last_epoch - 1
        return [base * (1 + math.cos(math.pi * cosine_epoch / self.max_epochs)) / 2
                for base in self.base_lrs]


class promptfl(torch.nn.Module):
    def __init__(self, args):
        super(promptfl, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        if {n for n, p in self.server_model.named_parameters() if p.requires_grad} != {'ctx'}:
            raise ValueError('PromptFL requires the frozen biomedclip_prompt model')
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=0.9, weight_decay=getattr(args, 'weight_decay', 5e-4),
                dampening=0, nesterov=False,
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args
        self.schedulers = [None] * args.n_clients
        self.scheduler_step_unit = 'local epoch'
        self.train_sample_counts = []
        self._loaders_attached = False

    def attach_train_loaders(self, loaders):
        if self._loaders_attached:
            raise RuntimeError('training loaders have already been attached')
        if len(loaders) != self.args.n_clients:
            raise ValueError('training loader count does not match clients')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if cid != unseen and loader is not None else 0
                  for cid, loader in enumerate(loaders)]
        if not sum(counts) or any(n <= 0 for cid, n in enumerate(counts) if cid != unseen):
            raise ValueError('every visible client needs a non-empty training set')
        self.train_sample_counts = counts
        visible_count = sum(n > 0 for n in counts)
        self.client_weight = [1. / visible_count if n else 0. for n in counts]
        for cid, loader in enumerate(loaders):
            if not counts[cid]:
                continue
            self.schedulers[cid] = PromptWarmupCosineLR(
                self.optimizers[cid], self.args.iters * self.args.wk_iters,
                getattr(self.args, 'prompt_warmup_lr', 1e-5))
            if hasattr(loader.dataset, 'transform'):
                loader.dataset.transform = transforms.Compose([
                    transforms.RandomResizedCrop(
                        224, scale=(.08, 1.), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((.48145466, .4578275, .40821073),
                                         (.26862954, .26130258, .27577711)),
                ])
        self._loaders_attached = True

    def clip_checkpoint_state_dict(self):
        return {
            'version': 1, 'client_weight': list(self.client_weight),
            'train_sample_counts': list(self.train_sample_counts),
            'schedulers': [None if s is None else s.state_dict() for s in self.schedulers],
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if (state.get('version') != 1 or state.get('client_weight') != self.client_weight
                or state.get('train_sample_counts') != self.train_sample_counts):
            raise ValueError('PromptFL training samples or aggregation weights changed')
        saved = state.get('schedulers')
        if not isinstance(saved, list) or len(saved) != len(self.schedulers):
            raise ValueError('missing PromptFL scheduler states')
        for scheduler, item in zip(self.schedulers, saved):
            if scheduler is None:
                if item is not None:
                    raise ValueError('held-out client cannot have a scheduler')
                continue
            expected = scheduler.state_dict()
            if not isinstance(item, dict) or set(item) != set(expected):
                raise ValueError('invalid PromptFL scheduler state')
            if any(item[key] != expected[key] for key in ('max_epochs', 'warmup_lr', 'base_lrs')):
                raise ValueError('PromptFL schedule configuration changed')
            if not isinstance(item['last_epoch'], int) or not 0 <= item['last_epoch'] <= item['max_epochs']:
                raise ValueError('invalid PromptFL local epoch count')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for scheduler, item in zip(self.schedulers, state['schedulers']):
            if scheduler is not None:
                scheduler.load_state_dict(item)

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.schedulers[c_idx] is None:
            raise RuntimeError('attach visible training loaders before local training')
        train_loss, train_acc = train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)
        self.schedulers[c_idx].step()
        return train_loss, train_acc

    def server_aggre(self):
        self.server_model, self.client_model = _prompt_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
