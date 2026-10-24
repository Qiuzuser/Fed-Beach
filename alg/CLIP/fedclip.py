"""FedCLIP's symmetric batch contrastive loss and per-round Adam recipe."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test


def fedclip_contrastive_loss(class_logits, labels):
    """Official B x B image/text CE, retaining repeated class prompts.

    With deterministic frozen text features, selecting each example's class
    column is equivalent to encoding its text separately, including duplicates.
    Labels select texts; CE targets are the image/text pair indices, not classes.
    """
    if (class_logits.ndim != 2 or labels.ndim != 1
            or len(class_logits) != len(labels) or len(labels) < 2):
        raise ValueError('FedCLIP contrastive loss requires a batch of at least two pairs')
    logits = class_logits.float()[:, labels]
    targets = torch.arange(len(labels), device=logits.device)
    return (F.cross_entropy(logits, targets)
            + F.cross_entropy(logits.t(), targets)) / 2


def _fedclip_communication(server_model, models, client_weights):
    """FedAvg over the trainable image adapter; backbone and text stay fixed."""
    with torch.no_grad():
        for key, p in server_model.named_parameters():
            if p.requires_grad:
                temp = torch.zeros_like(p.data)
                for idx, w in enumerate(client_weights):
                    temp += w * models[idx].state_dict()[key]
                p.data.copy_(temp)
                for model in models:
                    model.state_dict()[key].data.copy_(temp)
    return server_model, models


class fedclip(torch.nn.Module):
    def __init__(self, args):
        super(fedclip, self).__init__()
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [self._new_optimizer(model) for model in self.client_model]
        self.optimizer_rounds = [-1] * args.n_clients
        # Evaluation remains class prediction with BACC, not batch retrieval.
        self.loss_fun = nn.CrossEntropyLoss()

    def _new_optimizer(self, model):
        return optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.args.lr, betas=(0.9, 0.98), eps=1e-6,
            weight_decay=getattr(self.args, 'weight_decay', 0.2),
        )

    def clip_checkpoint_state_dict(self):
        return {'version': 1, 'optimizer_rounds': list(self.optimizer_rounds)}

    def validate_clip_checkpoint_state_dict(self, state):
        rounds = state.get('optimizer_rounds')
        if (state.get('version') != 1 or not isinstance(rounds, list)
                or len(rounds) != len(self.client_model)
                or any(type(r) is not int or r < -1 for r in rounds)):
            raise ValueError('invalid FedCLIP optimizer round state')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        self.optimizer_rounds = list(state['optimizer_rounds'])

    def client_train(self, c_idx, dataloader, round):
        model = self.client_model[c_idx]
        if self.optimizer_rounds[c_idx] != round:
            # Official Adam is rebuilt once per communication round, while
            # successive local epochs in that round share moments and steps.
            self.optimizers[c_idx] = self._new_optimizer(model)
            self.optimizer_rounds[c_idx] = round
        optimizer = self.optimizers[c_idx]
        model.train()
        loss_sum, batches, samples, correct = 0., 0, 0, 0
        for images, labels in dataloader:
            # Match the official len(text) > 1 guard, including singleton tails.
            if len(labels) < 2:
                continue
            images = images.to(self.args.device).float()
            labels = labels.to(self.args.device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(self.args.device):
                class_logits = model(images)
            loss = fedclip_contrastive_loss(class_logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
            samples += len(labels)
            correct += (class_logits.detach().argmax(1) == labels).sum().item()
        # A client containing only singleton batches performs no update.
        return (loss_sum / batches if batches else 0.,
                correct / samples if samples else 0.)

    def server_aggre(self):
        self.server_model, self.client_model = _fedclip_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
