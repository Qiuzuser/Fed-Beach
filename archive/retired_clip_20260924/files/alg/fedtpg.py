"""FedTPG: Federated Text-driven Prompt Generation for Vision-Language Models.

Reference: /public/qky/fed/FedTPG  (ICLR 2024, Bosch GmbH)
           federated/client.py  – local training
           federated/server.py  – FedAvg aggregation on prompt_learner

Algorithm summary
-----------------
1. Each client trains a shared PromptTranslator (meta-net) with CE loss.
   The meta-net generates CoOp-style context tokens from frozen class-name
   CLIP text features, so prompts are class-conditioned and data-driven.
2. Server performs simple FedAvg over ALL meta-net (PromptTranslator) params.
3. No regularisation term (score=0 in reference forward pass).

Hyper-parameters (from FedTPG defaults)
----------------------------------------
    SGD(meta_net.parameters(), lr=0.003, momentum=0.9, weight_decay=1e-5)
    cosine LR schedule (handled externally by main loop if desired)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


# ---------------------------------------------------------------------------
# Local training
# ---------------------------------------------------------------------------

def _fedtpg_train(model, dataloader, optimizer, device):
    """One local epoch of FedTPG training.

    Loss = CrossEntropy(logit_scale * norm(img_feat) @ norm(text_feat).T, y)
    where text_feat is obtained by running the full forward pass including
    the dynamically generated PromptTranslator context.
    """
    model.train()
    loss_all, total, correct = 0.0, 0, 0

    for images, labels in dataloader:
        images = images.to(device).float()
        labels = labels.to(device).long()

        with clip_autocast(device):
            logits = model(images)                # meta_net is active in train
            loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total    += labels.size(0)
        correct  += logits.argmax(dim=1).eq(labels).sum().item()

    n = max(len(dataloader), 1)
    return loss_all / n, correct / total if total else 0.0


# ---------------------------------------------------------------------------
# Server aggregation — simple FedAvg on meta_net parameters
# ---------------------------------------------------------------------------

def _fedtpg_communication(server_model, client_models, client_weights):
    """Weighted FedAvg on PromptTranslator (meta_net) parameters.

    Matches server.py aggregation: average all keys of prompt_learner
    (which is meta_net in our implementation).
    """
    server_sd  = server_model.state_dict()
    client_sds = [m.state_dict() for m in client_models]

    # keys that belong to PromptTranslator (meta_net)
    keys = [k for k in server_sd if k.startswith('meta_net.')]

    with torch.no_grad():
        for key in keys:
            agg = torch.zeros_like(server_sd[key], dtype=torch.float32)
            for w, sd in zip(client_weights, client_sds):
                agg += w * sd[key].float()
            server_sd[key].data.copy_(agg.to(server_sd[key].dtype))
            for sd in client_sds:
                sd[key].data.copy_(server_sd[key])

    return server_model, client_models


# ---------------------------------------------------------------------------
# Federated algorithm class
# ---------------------------------------------------------------------------

class fedtpg(torch.nn.Module):
    """FedTPG federated learning algorithm.

    Trains PromptTranslator (meta_net) with CE loss; aggregates meta_net
    parameters via weighted FedAvg.  All CLIP components remain frozen.

    Hyper-parameters:
        args.lr          -- learning rate (default 0.003, from FedTPG defaults)
        args.wk_iters    -- local iterations per round (default 1)
    """

    def __init__(self, args):
        super(fedtpg, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        # SGD optimizer matching FedTPG defaults (lr=0.003, momentum=0.9)
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[i].parameters()
                 if p.requires_grad],
                lr=args.lr,
                momentum=0.9,
                weight_decay=getattr(args, 'weight_decay', 1e-5),
            )
            for i in range(args.n_clients)
        ]

        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        return _fedtpg_train(
            self.client_model[c_idx],
            dataloader,
            self.optimizers[c_idx],
            self.args.device,
        )

    def server_aggre(self):
        self.server_model, self.client_model = _fedtpg_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader,
                    self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader,
                    self.loss_fun, self.args.device)
