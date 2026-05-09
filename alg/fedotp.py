import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import test
from network.prompt import sinkhorn_loss


def _otp_train(model, dataloader, optimizer, loss_fun, device, lam_ot, ot_eps, ot_iters):
    model.train()
    loss_all = 0
    total = 0
    correct = 0
    for data, target in dataloader:
        data = data.to(device).float()
        target = target.to(device).long()

        output = model(data)
        ce_loss = loss_fun(output, target)

        g = model.otp_visual.global_tokens
        l = model.otp_visual.local_tokens
        ot_loss = sinkhorn_loss(g, l, eps=ot_eps, n_iters=ot_iters)

        loss = ce_loss + lam_ot * ot_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total += target.size(0)
        pred = output.data.max(1)[1]
        correct += pred.eq(target.view(-1)).sum().item()

    return loss_all / len(dataloader), correct / total


def _otp_communication(server_model, models, client_weights):
    with torch.no_grad():
        for key, p in server_model.named_parameters():
            if 'global_tokens' in key or 'fc.' in key:
                temp = torch.zeros_like(p.data)
                for idx, w in enumerate(client_weights):
                    temp += w * models[idx].state_dict()[key]
                p.data.copy_(temp)
                for model in models:
                    model.state_dict()[key].data.copy_(temp)
    return server_model, models


class fedotp(torch.nn.Module):
    def __init__(self, args):
        super(fedotp, self).__init__()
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
        train_loss, train_acc = _otp_train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device,
            lam_ot=getattr(self.args, 'lam_ot', 0.1),
            ot_eps=getattr(self.args, 'ot_eps', 0.1),
            ot_iters=getattr(self.args, 'ot_iters', 50),
        )
        return train_loss, train_acc

    def server_aggre(self):
        self.server_model, self.client_model = _otp_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        train_loss, train_acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc

    def server_eval(self, dataloader):
        train_loss, train_acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc
