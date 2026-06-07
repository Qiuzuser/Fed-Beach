import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test


def _prompt_communication(server_model, models, client_weights):
    """FedAvg over all trainable parameters (prompts + classifier head).

    Following official PromptFL: every trainable parameter is shared globally.
    Frozen backbone params (requires_grad=False) are skipped.
    """
    trainable_keys = [
        k for k, p in server_model.named_parameters() if p.requires_grad
    ]

    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]

    with torch.no_grad():
        for key in trainable_keys:
            temp = torch.zeros_like(server_sd[key])
            for idx, w in enumerate(client_weights):
                temp += w * client_sds[idx][key]
            server_sd[key].data.copy_(temp)
            for sd in client_sds:
                sd[key].data.copy_(temp)

    return server_model, models


class promptfl(torch.nn.Module):
    def __init__(self, args):
        super(promptfl, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=0.9, weight_decay=5e-4,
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
