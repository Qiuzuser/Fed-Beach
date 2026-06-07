"""FedSA-LoRA: Selective Aggregation for Low-Rank Adaptation in Federated Learning.

Reference: ICLR 2025. Official implementation lives in
/public/qky/fed/FedSA-LoRA (see federatedscope/glue/yamls/fedsa-lora.yaml:
local_param: ['lora_B', 'classifier']).

Design:
  - lora_A: shared (FedAvg-aggregated)
  - lora_B: kept local per client (personalized)
  - classifier: frozen text features + cosine similarity (no trainable fc)

Server-side evaluation note: the official paper never evaluates a single
"global" model — only personalized clients. To still report A_G / A_U in our
Leave-One-Out protocol we let server_eval use the aggregated `lora_A` together
with the *average* of clients' `lora_B` parameters (temporary copy, not
broadcast back to clients), which is the most natural way to obtain a single
global-ish model from a FedSA-LoRA run.
"""
import copy

import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test


def _salora_communication(server_model, models, client_weights):
    """Aggregate ONLY lora_A; lora_B and fc stay personal on each client."""
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]
    a_keys = [k for k in server_sd if 'lora_A' in k]
    with torch.no_grad():
        for key in a_keys:
            temp = torch.zeros_like(server_sd[key])
            for w, sd in zip(client_weights, client_sds):
                temp += w * sd[key]
            server_sd[key].data.copy_(temp)
            for sd in client_sds:
                sd[key].data.copy_(temp)
    return server_model, models


class fedsalora(torch.nn.Module):
    def __init__(self, args):
        super(fedsalora, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr,
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        return train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)

    def server_aggre(self):
        self.server_model, self.client_model = _salora_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        """Eval with aggregated lora_A + averaged lora_B from clients.

        The averaging happens only on a temporary state_dict held by
        server_model; clients are left untouched (lora_B remains personal).
        """
        server_sd = self.server_model.state_dict()
        backup = {k: server_sd[k].clone() for k in server_sd
                  if 'lora_B' in k}
        try:
            with torch.no_grad():
                for key in backup:
                    temp = torch.zeros_like(server_sd[key])
                    for w, m in zip(self.client_weight, self.client_model):
                        temp += w * m.state_dict()[key]
                    server_sd[key].data.copy_(temp)
            return test(
                self.server_model, dataloader, self.loss_fun, self.args.device)
        finally:
            with torch.no_grad():
                for key, val in backup.items():
                    server_sd[key].data.copy_(val)
