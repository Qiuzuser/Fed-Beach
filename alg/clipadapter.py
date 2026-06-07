import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test


def _clipadapter_communication(server_model, models, client_weights):
    """FedAvg over all trainable parameters (adapter + fc)."""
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


class clipadapter(torch.nn.Module):
    def __init__(self, args):
        super(clipadapter, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.Adam(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, weight_decay=5e-4,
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
