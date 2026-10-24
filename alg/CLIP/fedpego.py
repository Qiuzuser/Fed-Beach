"""FedAvg + PEGO-CLIP: official Adam/loss recipe, dual-tower Q/K/V groups.

Official PEGO: JudgingH/PEGO, fb8700b4b92b0db168e1fb56b54d1631026c4f11.
All groups keep stable identities across clients and communication rounds.
"""
import torch
from torch import nn
from torchvision import transforms

from alg.CLIP.fedavglora import _lora_communication
from network.common.pego import pego_penalties
from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test
from util.clip.image_transforms import CompatibleColorJitter


class fedpego(nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.model != 'biomedclip_pego':
            raise ValueError('fedpego requires --model biomedclip_pego')
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        self.optimizers = [torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr,
            weight_decay=args.weight_decay, betas=(.9, .999), eps=1e-8)
            for model in self.client_model]
        self.loss_fun = nn.CrossEntropyLoss()
        self._loaders_attached = False
        self.train_sample_counts = []

    def attach_train_loaders(self, loaders):
        if self._loaders_attached:
            raise RuntimeError('training loaders have already been attached')
        if len(loaders) != self.args.n_clients:
            raise ValueError('training loader count does not match clients')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if loader is not None and cid != unseen else 0
                  for cid, loader in enumerate(loaders)]
        if not sum(counts) or any(n <= 0 for cid, n in enumerate(counts) if cid != unseen):
            raise ValueError('every visible client needs a non-empty training set')
        self.train_sample_counts = counts
        self.client_weight = [n / sum(counts) for n in counts]
        for cid, loader in enumerate(loaders):
            if counts[cid] and hasattr(loader.dataset, 'transform'):
                # Official DomainBed augmentation; normalization follows the
                # BiomedCLIP benchmark, consistently with validation/test.
                loader.dataset.transform = transforms.Compose([
                    transforms.RandomResizedCrop(224, scale=(.7, 1.)),
                    transforms.RandomHorizontalFlip(),
                    CompatibleColorJitter(.3, .3, .3, .3),
                    transforms.RandomGrayscale(p=.1),
                    transforms.ToTensor(),
                    transforms.Normalize((.48145466, .4578275, .40821073),
                                         (.26862954, .26130258, .27577711)),
                ])
        self._loaders_attached = True

    def clip_checkpoint_state_dict(self):
        return {'version': 1, 'client_weight': list(self.client_weight),
                'train_sample_counts': list(self.train_sample_counts)}

    def validate_clip_checkpoint_state_dict(self, state):
        if state != self.clip_checkpoint_state_dict():
            raise ValueError('PEGO training sample counts or aggregation weights changed')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.client_weight[c_idx] <= 0:
            raise RuntimeError('attach visible training loaders before local training')
        model, optimizer = self.client_model[c_idx], self.optimizers[c_idx]
        model.train()
        totals = dict(classification_loss=0., preserve_loss=0., diversify_loss=0.,
                      weighted_regularization=0., total_loss=0.)
        correct, samples, batches = 0, 0, 0
        for data, target in dataloader:
            data, target = data.to(self.args.device).float(), target.to(self.args.device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(self.args.device):
                output = model(data)
                classification = self.loss_fun(output, target)
            # FP32 regularization preserves the official elementwise L1 sum
            # while the model forward uses the benchmark's BF16 autocast.
            preserve, diversify = pego_penalties(model)
            regularization = self.args.pego_lambda * (preserve + diversify)
            loss = classification + regularization
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite PEGO objective; round was not aggregated')
            loss.backward()
            optimizer.step()
            for key, value in zip(totals, (classification, preserve, diversify, regularization, loss)):
                totals[key] += value.detach().item()
            correct += (output.argmax(dim=-1) == target).sum().item()
            samples += target.numel()
            batches += 1
        if batches == 0:
            raise ValueError('PEGO local training requires a non-empty loader')
        components = {key: value / batches for key, value in totals.items()}
        return components['total_loss'], correct / samples, components

    def server_aggre(self):
        # Keys contain tower/layer/projection/group ID; average each A/B
        # separately. Never mix groups, reinitialize factors, or average BA.
        self.server_model, self.client_model = _lora_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)
