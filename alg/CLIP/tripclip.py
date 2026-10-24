"""TRIP-CLIP: sample-weighted federated text experts with parameter-free routing."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms

from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test


def trip_objective(logits, teacher_logits, labels, coefficient=1.):
    """Official soft-target CE (KL(teacher || student) plus teacher entropy)."""
    logits, teacher_logits = logits.float(), teacher_logits.detach().float()
    classification = F.cross_entropy(logits, labels)
    teacher_prob = F.softmax(teacher_logits, dim=-1)
    anchor = -(teacher_prob * F.log_softmax(logits, dim=-1)).sum(-1).mean()
    return classification + coefficient * anchor, classification, anchor


@torch.no_grad()
def trip_communication(server, clients, weights):
    if len(clients) != len(weights) or any(not math.isfinite(w) or w < 0 for w in weights) \
            or not math.isclose(sum(weights), 1.):
        raise ValueError('TRIP aggregation weights must be non-negative and sum to one')
    visible = [(weight, model) for weight, model in zip(weights, clients) if weight > 0]
    for _, model in visible:
        if model.ctx.shape != server.ctx.shape or not torch.equal(model.route_keys, server.route_keys):
            raise ValueError('TRIP expert identities/static keys differ between clients')
    average = torch.zeros_like(server.ctx, dtype=torch.float32)
    for weight, model in visible:
        average.add_(model.ctx.float(), alpha=weight)
    server.ctx.copy_(average)
    for _, model in visible:
        model.ctx.copy_(server.ctx)


class tripclip(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # Tiny CPU clustering operations suffer from the host's large default
        # thread pool. This training entry runs one algorithm per process.
        torch.set_num_threads(min(torch.get_num_threads(), args.trip_cpu_threads))
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        self.loss_fun = nn.CrossEntropyLoss()
        self.optimizers = [self._optimizer(model, args.lr) for model in self.client_model]
        self.client_round = [-1] * args.n_clients
        self.completed_rounds = 0
        self.train_sample_counts = []
        self._loaders_attached = False

    def _optimizer(self, model, lr):
        return torch.optim.AdamW([model.ctx], lr=lr, betas=(.9, .98), eps=1e-7,
                                 weight_decay=self.args.weight_decay)

    @staticmethod
    def _prepare_loader(loader):
        if loader is None:
            return
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            dataset.transform = transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224), transforms.ToTensor(),
                transforms.Normalize((.48145466, .4578275, .40821073),
                                     (.26862954, .26130258, .27577711)),
            ])

    def attach_eval_loaders(self, val_loaders, test_loaders):
        # Routing is per image and never fits anything to validation/target
        # data. All splits use the same frozen CLIP preprocessing.
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def attach_train_loaders(self, loaders):
        if self._loaders_attached or len(loaders) != self.args.n_clients:
            raise ValueError('TRIP requires one initial training-loader attachment per client')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if cid != unseen and loader is not None else 0
                  for cid, loader in enumerate(loaders)]
        if not sum(counts) or any(n <= 0 for cid, n in enumerate(counts) if cid != unseen):
            raise ValueError('every visible TRIP client needs a non-empty training set')
        self.train_sample_counts = counts
        self.client_weight = [n / sum(counts) for n in counts]
        # Official precomputed routes and training images use CLIP's fixed
        # Resize/CenterCrop preprocessing, not random medical augmentation.
        for cid, loader in enumerate(loaders):
            if counts[cid]:
                self._prepare_loader(loader)
        self._loaders_attached = True

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.client_weight[c_idx] <= 0:
            raise RuntimeError('attach visible training data before TRIP training')
        if round != self.completed_rounds:
            raise ValueError('TRIP local round differs from the completed communication count')
        model = self.client_model[c_idx]
        if self.client_round[c_idx] != round:
            # This reset is deliberate: the official script builds AdamW inside
            # its round loop, while retaining it across local epochs of that round.
            self.optimizers[c_idx] = self._optimizer(model, self.args.lr * self.args.trip_gamma ** round)
            self.client_round[c_idx] = round
        optimizer = self.optimizers[c_idx]
        model.train()
        totals = dict(classification_loss=0., anchor_loss=0., total_loss=0.)
        correct, samples = 0, 0
        for images, labels in dataloader:
            images, labels = images.to(self.args.device).float(), labels.to(self.args.device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(self.args.device):
                logits, teacher, _ = model(images, return_teacher=True)
            loss, classification, anchor = trip_objective(logits, teacher, labels, self.args.trip_anchor)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite TRIP training objective')
            loss.backward()
            optimizer.step()
            for key, value in zip(totals, (classification, anchor, loss)):
                totals[key] += value.item() * len(labels)
            correct += (logits.detach().argmax(-1) == labels).sum().item()
            samples += len(labels)
        if not samples:
            raise ValueError('TRIP local training requires a non-empty loader')
        components = {name: value / samples for name, value in totals.items()}
        components['learning_rate'] = optimizer.param_groups[0]['lr']
        return components['total_loss'], correct / samples, components

    def server_aggre(self):
        if not self._loaders_attached:
            raise RuntimeError('attach training data before TRIP aggregation')
        if any(r != self.completed_rounds for r, w in zip(self.client_round, self.client_weight) if w > 0):
            raise RuntimeError('every visible TRIP client must train before aggregation')
        trip_communication(self.server_model, self.client_model, self.client_weight)
        self.completed_rounds += 1

    def clip_efficiency_payload(self, client_id):
        ctx = self.client_model[client_id].ctx
        return {'upload': ctx, 'download': ctx}

    def clip_checkpoint_state_dict(self):
        return {'version': 1, 'train_sample_counts': list(self.train_sample_counts),
                'client_weight': list(self.client_weight), 'client_round': list(self.client_round),
                'completed_rounds': self.completed_rounds}

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1 or not self._loaders_attached:
            raise ValueError('unsupported TRIP checkpoint')
        if state.get('train_sample_counts') != self.train_sample_counts or state.get('client_weight') != self.client_weight:
            raise ValueError('TRIP visible training sample counts changed')
        count, rounds = state.get('completed_rounds'), state.get('client_round')
        if not isinstance(count, int) or not 0 <= count <= self.args.iters or not isinstance(rounds, list) \
                or len(rounds) != self.args.n_clients:
            raise ValueError('invalid TRIP communication state')
        if any(r != (count - 1 if weight > 0 else -1) for r, weight in zip(rounds, self.client_weight)):
            raise ValueError('inconsistent TRIP client rounds')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        self.completed_rounds = state['completed_rounds']
        self.client_round = list(state['client_round'])

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)
