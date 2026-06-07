import torch
import torch.nn as nn
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import train, test


def _otp_communication(server_model, models, client_weights):
    """FedAvg only on the global prompt slot ctx[0]; ctx[1] stays local.

    Following official FedOTP (GLP-OT): each client splits its ctx into a
    global half (index 0) and a local half (index 1); only the global half
    is averaged across clients each round.
    """
    with torch.no_grad():
        ctx_avg = torch.zeros_like(server_model.ctx.data[0])
        for w, m in zip(client_weights, models):
            ctx_avg += w * m.ctx.data[0]
        server_model.ctx.data[0].copy_(ctx_avg)
        for m in models:
            m.ctx.data[0].copy_(ctx_avg)

    return server_model, models


class fedotp(torch.nn.Module):
    def __init__(self, args):
        super(fedotp, self).__init__()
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
        return train(
            self.client_model[c_idx], dataloader, self.optimizers[c_idx],
            self.loss_fun, self.args.device)

    def server_aggre(self):
        self.server_model, self.client_model = _otp_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        """Server-side evaluation: average clients' local prompt (ctx[1]) into
        server model temporarily, so that the two prompt groups remain diverse.
        This avoids the degenerate case of identical prompts which makes OT
        meaningless.
        """
        saved = self.server_model.ctx.data[1].clone()
        with torch.no_grad():
            avg_local = torch.zeros_like(self.server_model.ctx.data[1])
            for w, m in zip(self.client_weight, self.client_model):
                avg_local += w * m.ctx.data[1]
            self.server_model.ctx.data[1].copy_(avg_local)
        try:
            return test(
                self.server_model, dataloader, self.loss_fun, self.args.device)
        finally:
            with torch.no_grad():
                self.server_model.ctx.data[1].copy_(saved)
