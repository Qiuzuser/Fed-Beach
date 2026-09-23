"""FedAvg + the released visual CLIP-Adapter (gaopengcuhk, 08d07f8).

The supplied paper specifies LR=1e-5 and otherwise refers to CoOp. Use its
SGD/momentum/epoch warmup-cosine recipe. Federation (sample-weighted adapter
averaging, persistent per-client momentum, total-local-epoch schedule) is our
benchmark adaptation, not an experiment in the original CLIP-Adapter paper.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from alg.promptfl import PromptWarmupCosineLR
from util.modelsel import modelsel
from util.traineval import train, test


def _clipadapter_communication(server_model, models, client_weights):
    """FedAvg of adapter matrices only; never read the held-out client's model."""
    if len(models) != len(client_weights) or any(not math.isfinite(w) or w < 0 for w in client_weights) \
            or not math.isclose(sum(client_weights), 1.):
        raise ValueError('CLIP-Adapter weights must be non-negative and sum to one')
    keys = {name for name, p in server_model.named_parameters() if p.requires_grad}
    if keys != {'adapter.0.weight', 'adapter.2.weight'}:
        raise ValueError('CLIP-Adapter must train only its two visual-output adapter matrices')
    visible = [(weight, dict(model.named_parameters()))
               for weight, model in zip(client_weights, models) if weight > 0]
    with torch.no_grad():
        for key, parameter in server_model.named_parameters():
            if key not in keys:
                continue
            averaged = torch.zeros_like(parameter, dtype=torch.float32)
            for weight, parameters in visible:
                averaged.add_(parameters[key].float(), alpha=weight)
            parameter.copy_(averaged)
            for _, parameters in visible:
                parameters[key].copy_(parameter)
    return server_model, models


class clipadapter(torch.nn.Module):
    def __init__(self, args):
        super(clipadapter, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        for model in [self.server_model, *self.client_model]:
            if {n for n, p in model.named_parameters() if p.requires_grad} != {
                    'adapter.0.weight', 'adapter.2.weight'}:
                raise ValueError('CLIP-Adapter requires the frozen biomedclip_adapter model')
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=.9, dampening=0, nesterov=False,
                weight_decay=args.weight_decay,
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args
        self.schedulers = [None] * args.n_clients
        self.scheduler_step_unit = 'local epoch'
        self.train_sample_counts = []
        self._loaders_attached = False

    @staticmethod
    def _prepare_loader(loader, training=False):
        if loader is None:
            return
        # Isolate transforms when a caller uses train/val Subsets of one dataset.
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset.dataset = copy.copy(dataset.dataset)
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            image_ops = [transforms.RandomResizedCrop(
                224, scale=(.08, 1.), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip()] if training else [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224)]
            dataset.transform = transforms.Compose([
                *image_ops, transforms.ToTensor(),
                transforms.Normalize((.48145466, .4578275, .40821073),
                                     (.26862954, .26130258, .27577711)),
            ])

    def attach_train_loaders(self, loaders):
        if self._loaders_attached or len(loaders) != self.args.n_clients:
            raise ValueError('attach one training loader per CLIP-Adapter client exactly once')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if cid != unseen and loader is not None else 0
                  for cid, loader in enumerate(loaders)]
        if not sum(counts) or any(n <= 0 for cid, n in enumerate(counts) if cid != unseen):
            raise ValueError('every visible client needs a non-empty training set')
        self.train_sample_counts = counts
        self.args.clipadapter_train_sample_counts = list(counts)
        self.client_weight = [n / sum(counts) for n in counts]
        for cid, loader in enumerate(loaders):
            if counts[cid]:
                # Same Dassl warmup/cosine used by CoOp; independent client clocks.
                self.schedulers[cid] = PromptWarmupCosineLR(
                    self.optimizers[cid], self.args.iters * self.args.wk_iters, warmup_lr=1e-5)
                self._prepare_loader(loader, training=True)
        self._loaders_attached = True

    def attach_eval_loaders(self, val_loaders, test_loaders):
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def clip_checkpoint_state_dict(self):
        return {
            'version': 1, 'client_weight': list(self.client_weight),
            'train_sample_counts': list(self.train_sample_counts),
            'schedulers': [None if s is None else s.state_dict() for s in self.schedulers],
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if (state.get('version') != 1 or state.get('client_weight') != self.client_weight
                or state.get('train_sample_counts') != self.train_sample_counts):
            raise ValueError('CLIP-Adapter samples or aggregation weights changed')
        saved = state.get('schedulers')
        if not isinstance(saved, list) or len(saved) != len(self.schedulers):
            raise ValueError('missing CLIP-Adapter scheduler states')
        for scheduler, item in zip(self.schedulers, saved):
            if scheduler is None:
                if item is not None:
                    raise ValueError('held-out client cannot have a scheduler')
                continue
            expected = scheduler.state_dict()
            if not isinstance(item, dict) or set(item) != set(expected):
                raise ValueError('invalid CLIP-Adapter scheduler state')
            if any(item[k] != expected[k] for k in ('max_epochs', 'warmup_lr', 'base_lrs')):
                raise ValueError('CLIP-Adapter schedule configuration changed')
            if not isinstance(item['last_epoch'], int) or not 0 <= item['last_epoch'] <= item['max_epochs']:
                raise ValueError('invalid CLIP-Adapter local epoch count')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for scheduler, item in zip(self.schedulers, state['schedulers']):
            if scheduler is not None:
                scheduler.load_state_dict(item)

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.schedulers[c_idx] is None:
            raise RuntimeError('attach visible training loaders before CLIP-Adapter training')
        lr = self.optimizers[c_idx].param_groups[0]['lr']
        train_loss, train_acc = train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)
        self.schedulers[c_idx].step()
        return train_loss, train_acc, {'classification_loss': train_loss,
                                      'total_loss': train_loss, 'learning_rate': lr}

    def server_aggre(self):
        if not self._loaders_attached:
            raise RuntimeError('attach training loaders before sample-weighted aggregation')
        self.server_model, self.client_model = _clipadapter_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
