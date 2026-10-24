"""Federated Share-A LoRA, adapted to the dual-tower CLIP benchmark.

Official recipe: Pengxin-Guo/FedSA-LoRA, commit
5e616a06e806a8804e09820ddebfcbd2363f0a2f, glue/yamls/fedsa-lora.yaml.
Both A/B train with SGD; only A is sample-weighted and broadcast. Text
features are recomputed through the adapted text tower (no extra classifier).
For G/U only, collect visible clients' B once per evaluation and take their
arithmetic mean. This benchmark extension incurs B uploads but never
overwrites private client B. See docs/CLIP_FedSA_LoRA.md.
"""
import math

import torch
import torch.nn as nn
import torch.optim as optim

from util.clip.model_selection import modelsel
from util.clip.training import train, test


def _salora_communication(server_model, models, client_weights):
    """Aggregate/broadcast ONLY A among visible clients; preserve private B."""
    if len(models) != len(client_weights):
        raise ValueError('models and client_weights must have equal lengths')
    if (any(not math.isfinite(w) or w < 0 for w in client_weights)
            or not math.isclose(sum(client_weights), 1.0)):
        raise ValueError('client_weights must be non-negative and sum to one')
    server_params = dict(server_model.named_parameters())
    trainable_keys = [k for k, p in server_params.items() if p.requires_grad]
    if not trainable_keys or any(
            'lora_A' not in k and 'lora_B' not in k for k in trainable_keys):
        raise ValueError('CLIP FedSA-LoRA must train only LoRA A/B parameters')
    a_keys = [k for k in trainable_keys if 'lora_A' in k]
    if not a_keys or not any('lora_B' in k for k in trainable_keys):
        raise ValueError('FedSA-LoRA requires both trainable A and B')
    # Exclude held-out tensors entirely: 0 * NaN would still poison the mean.
    clients = [(w, dict(model.named_parameters()))
               for w, model in zip(client_weights, models) if w > 0]
    with torch.no_grad():
        for key in a_keys:
            temp = torch.zeros_like(server_params[key])
            for weight, params in clients:
                temp.add_(params[key], alpha=weight)
            server_params[key].copy_(temp)
            for _, params in clients:
                params[key].copy_(temp)
    return server_model, models


class fedsalora(torch.nn.Module):
    def __init__(self, args):
        super(fedsalora, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=0.0,
                weight_decay=getattr(args, 'weight_decay', 0.0),
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args
        self._global_eval_ready = False
        self._loaders_attached = False
        self.train_sample_counts = []

    def attach_train_loaders(self, loaders):
        """Official sample-weighted A aggregation under the local-epoch budget."""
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
        self.client_weight = [n / sum(counts) for n in counts]
        self._loaders_attached = True

    def clip_checkpoint_state_dict(self):
        return {
            'version': 1, 'client_weight': list(self.client_weight),
            'train_sample_counts': list(self.train_sample_counts),
            'global_eval_ready': self._global_eval_ready,
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1:
            raise ValueError('unsupported CLIP FedSA-LoRA training state')
        if (state.get('client_weight') != self.client_weight
                or state.get('train_sample_counts') != self.train_sample_counts):
            raise ValueError('visible training sample counts or aggregation weights changed')
        if not isinstance(state.get('global_eval_ready'), bool):
            raise ValueError('missing global B evaluation state')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        self._global_eval_ready = state['global_eval_ready']

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.client_weight[c_idx] <= 0:
            raise RuntimeError('attach visible training loaders before local training')
        self._global_eval_ready = False
        return train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)

    def server_aggre(self):
        self.server_model, self.client_model = _salora_communication(
            self.server_model, self.client_model, self.client_weight)
        self._global_eval_ready = False

    def client_eval(self, c_idx, dataloader):
        return test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def clip_evaluation_payload(self, client_id):
        # B remains a personalized training parameter, but is uploaded for G/U.
        return {'upload': {k: p for k, p in
                           self.client_model[client_id].named_parameters()
                           if 'lora_B' in k}, 'download': {}}

    def prepare_global_evaluation(self, visible_client_ids):
        """Collect visible clients' B once and reuse for this evaluation event."""
        visible = tuple(visible_client_ids)
        expected = {cid for cid, w in enumerate(self.client_weight) if w > 0}
        if not visible or len(set(visible)) != len(visible) or set(visible) != expected:
            raise ValueError('global B requires all visible clients exactly once, excluding held-out clients')
        server_params = dict(self.server_model.named_parameters())
        clients = [dict(self.client_model[cid].named_parameters()) for cid in visible]
        with torch.no_grad():
            for key, param in server_params.items():
                if 'lora_B' not in key:
                    continue
                temp = torch.zeros_like(param)
                for params in clients:
                    temp.add_(params[key], alpha=1.0 / len(visible))
                param.copy_(temp)
        self._global_eval_ready = True

    def server_eval(self, dataloader):
        if not getattr(self, '_global_eval_ready', False):
            self.prepare_global_evaluation([
                cid for cid, weight in enumerate(self.client_weight) if weight > 0])
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)
