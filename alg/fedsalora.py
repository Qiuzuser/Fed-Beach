import math
import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test
from network.lora import LoRALinear


def _reinit_lora_A(model):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))


def _salora_communication(server_model, models, client_weights):
    with torch.no_grad():
        # aggregate only lora_B keys globally; lora_A and fc stay local
        b_keys = [k for k in server_model.state_dict().keys()
                  if 'lora_B' in k]
        for key in b_keys:
            temp = torch.zeros_like(server_model.state_dict()[key])
            for idx, w in enumerate(client_weights):
                temp += w * models[idx].state_dict()[key]
            server_model.state_dict()[key].data.copy_(temp)
            for model in models:
                model.state_dict()[key].data.copy_(temp)

        # re-initialize lora_A on each client after aggregation
        for model in models:
            _reinit_lora_A(model)

    return server_model, models


class fedsalora(torch.nn.Module):
    def __init__(self, args):
        super(fedsalora, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.AdamW(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr
            )
            for idx in range(args.n_clients)
        ]
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        train_loss, train_acc = train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_aggre(self):
        self.server_model, self.client_model = _salora_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
