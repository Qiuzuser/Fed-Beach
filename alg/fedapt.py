import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import test


def _apt_train(model, dataloader, optimizer, device, client_id):
    """Client local training: CE on class logits + CE on domain logits.

    Domain target is the (relative) client id used during this experiment.
    """
    model.train()
    loss_all, total, correct = 0.0, 0, 0
    for data, target in dataloader:
        data = data.to(device).float()
        target = target.to(device).long()
        domain_target = torch.full_like(target, client_id)

        domain_logits, class_logits = model(data, client_id=client_id)
        loss = F.cross_entropy(class_logits, target) + F.cross_entropy(domain_logits, domain_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total += target.size(0)
        correct += class_logits.argmax(dim=1).eq(target).sum().item()
    return loss_all / len(dataloader), correct / total


def _apt_eval_client(model, dataloader, device, client_id):
    model.eval()
    loss_fun = nn.CrossEntropyLoss()
    total, correct, loss_all = 0, 0, 0.0
    with torch.no_grad():
        for data, target in dataloader:
            data = data.to(device).float()
            target = target.to(device).long()
            _, class_logits = model(data, client_id=client_id)
            loss_all += loss_fun(class_logits, target).item()
            total += target.size(0)
            correct += class_logits.argmax(dim=1).eq(target).sum().item()
    return loss_all / len(dataloader), correct / total


def _apt_communication(server_model, models, client_weights):
    """Equal-weight FedAvg over ctx_global and cquery.weight (official uses 1/N)."""
    keys_to_avg = ['ctx_global', 'cquery.weight']
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]
    n = len(models)
    with torch.no_grad():
        for key in keys_to_avg:
            temp = torch.zeros_like(server_sd[key])
            for sd in client_sds:
                temp += sd[key]
            temp /= n
            server_sd[key].data.copy_(temp)
            for sd in client_sds:
                sd[key].data.copy_(temp)
    return server_model, models


class fedapt(torch.nn.Module):
    def __init__(self, args):
        super(fedapt, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=0.9, weight_decay=1e-5,
            )
            for idx in range(args.n_clients)
        ]
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        return _apt_train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.args.device, c_idx)

    def server_aggre(self):
        self.server_model, self.client_model = _apt_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return _apt_eval_client(
            self.client_model[c_idx], dataloader, self.args.device, c_idx)

    def server_eval(self, dataloader):
        """Server-side eval uses cquery to estimate per-image domain weights
        and mixes the frozen keys accordingly (no client_id passed)."""
        return test(
            self.server_model, dataloader, nn.CrossEntropyLoss(), self.args.device)
