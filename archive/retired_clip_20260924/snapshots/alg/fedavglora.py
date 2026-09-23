"""FedAvg of A/B separately, with the official CLIP-LoRA local optimizer.

Reference: MaxZanella/CLIP-LoRA, commit ce3701ba370576f082e1295fbd90760961ead724.
Cosine decay spans the benchmark's local update budget, not 500 * shots.
"""
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from util.modelsel import modelsel
from util.traineval import train, test


def _lora_communication(server_model, models, client_weights):
    """Average A and B independently using visible-client sample weights."""
    if len(models) != len(client_weights):
        raise ValueError('models and client_weights must have equal lengths')
    if (any(not math.isfinite(w) or w < 0 for w in client_weights)
            or not math.isclose(sum(client_weights), 1.0)):
        raise ValueError('client_weights must be non-negative and sum to one')
    server_params = dict(server_model.named_parameters())
    trainable_keys = [k for k, p in server_params.items() if p.requires_grad]
    if not trainable_keys or any(
            'lora_A' not in k and 'lora_B' not in k for k in trainable_keys):
        raise ValueError('FedAvg+LoRA must train only LoRA A/B parameters')
    clients = [(w, dict(model.named_parameters()))
               for w, model in zip(client_weights, models) if w > 0]
    with torch.no_grad():
        for key in trainable_keys:
            temp = torch.zeros_like(server_params[key])
            for weight, params in clients:
                temp.add_(params[key], alpha=weight)
            server_params[key].copy_(temp)
            for _, params in clients:
                params[key].copy_(temp)
    return server_model, models


class fedavglora(torch.nn.Module):
    def __init__(self, args):
        super(fedavglora, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.AdamW(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, weight_decay=getattr(args, 'weight_decay', 1e-2),
                betas=(0.9, 0.999), eps=1e-8,
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args
        self.schedulers = [None] * args.n_clients
        self.local_steps_per_round = [0] * args.n_clients
        self._loaders_attached = False

    def attach_train_loaders(self, loaders):
        """Use only visible training data for FedAvg weights and cosine clocks."""
        if self._loaders_attached:
            raise RuntimeError('training loaders have already been attached')
        if len(loaders) != self.args.n_clients:
            raise ValueError('training loader count does not match clients')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if cid != unseen and loader is not None else 0
                  for cid, loader in enumerate(loaders)]
        if any(counts[cid] <= 0 for cid in range(len(loaders)) if cid != unseen):
            raise ValueError('every visible client needs a non-empty training set')
        total = sum(counts)
        self.client_weight = [n / total for n in counts]
        for cid, loader in enumerate(loaders):
            if not counts[cid]:
                continue
            steps = len(loader) * self.args.wk_iters
            if steps <= 0 or self.args.iters <= 0:
                raise ValueError('cosine schedule requires a positive training budget')
            self.local_steps_per_round[cid] = steps
            self.schedulers[cid] = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizers[cid], T_max=self.args.iters * steps,
                eta_min=getattr(self.args, 'lora_eta_min', 1e-6))
            if hasattr(loader.dataset, 'transform'):
                # Official main.py training augmentation; validation/test retain
                # the shared benchmark preprocessing and sample membership.
                loader.dataset.transform = transforms.Compose([
                    transforms.RandomResizedCrop(
                        224, scale=(0.08, 1.0),
                        interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        (0.48145466, 0.4578275, 0.40821073),
                        (0.26862954, 0.26130258, 0.27577711)),
                ])
        self._loaders_attached = True

    def clip_checkpoint_state_dict(self):
        return {
            'version': 1, 'client_weight': list(self.client_weight),
            'local_steps_per_round': list(self.local_steps_per_round),
            'schedulers': [s.state_dict() if s is not None else None
                           for s in self.schedulers],
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1:
            raise ValueError('unsupported CLIP-LoRA training state')
        if (state.get('client_weight') != self.client_weight
                or state.get('local_steps_per_round') != self.local_steps_per_round):
            raise ValueError('visible training sample counts or local steps changed')
        saved = state.get('schedulers')
        if not isinstance(saved, list) or len(saved) != len(self.schedulers):
            raise ValueError('scheduler count does not match clients')
        for scheduler, item in zip(self.schedulers, saved):
            if scheduler is None:
                if item is not None:
                    raise ValueError('held-out client cannot have a scheduler')
                continue
            expected = scheduler.state_dict()
            if not isinstance(item, dict) or set(item) != set(expected):
                raise ValueError('missing or invalid cosine scheduler state')
            if any(item[key] != expected[key] for key in ('T_max', 'eta_min', 'base_lrs')):
                raise ValueError('cosine schedule configuration changed')
            if not isinstance(item['last_epoch'], int) or not 0 <= item['last_epoch'] <= item['T_max']:
                raise ValueError('invalid local optimizer step count')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for scheduler, saved in zip(self.schedulers, state['schedulers']):
            if scheduler is not None:
                scheduler.load_state_dict(saved)

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.schedulers[c_idx] is None:
            raise RuntimeError('attach visible training loaders before local training')
        train_loss, train_acc = train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device, scheduler=self.schedulers[c_idx])
        return train_loss, train_acc

    def server_aggre(self):
        self.server_model, self.client_model = _lora_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc


class fedavglora_r16(fedavglora):
    """Separate rank-16 comparison run; otherwise the CLIP-LoRA recipe."""
