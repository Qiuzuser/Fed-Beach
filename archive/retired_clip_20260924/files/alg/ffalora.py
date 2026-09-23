import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test


def _ffalora_communication(server_model, models, client_weights):
    """Weighted FedAvg over the trainable lora_B parameters."""
    if len(models) != len(client_weights):
        raise ValueError("models and client_weights must have equal lengths")
    b_keys = [k for k, p in server_model.named_parameters() if p.requires_grad]
    with torch.no_grad():
        for key in b_keys:
            temp = torch.zeros_like(server_model.state_dict()[key])
            for weight, model in zip(client_weights, models):
                temp += weight * model.state_dict()[key]
            server_model.state_dict()[key].data.copy_(temp)
            for model in models:
                model.state_dict()[key].data.copy_(temp)
    return server_model, models


class ffalora(torch.nn.Module):
    def __init__(self, args):
        super(ffalora, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.SGD(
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
        self.server_model, self.client_model = _ffalora_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
