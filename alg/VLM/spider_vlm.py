"""FedAvg + SPIDER‡, the supplied PDF's federated LLaVA-Med adaptation."""
import copy
import math
import random

import numpy as np
import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavg_vlm import fedavg_vlm
from alg.VLM.fedavglora_vlm import _cpu_snapshot
from network.VLM.spider_vlm import SpiderAdamW, train_spider


SPIDER_PROTOCOL = 'fedavg_spider_last_blocks_fixed_anchor_fp32_v1'


def spider_config(args):
    return dict(
        implementation=SPIDER_PROTOCOL,
        reference='WenkeHuang/SPIDER@197c93454560095ed357e1ebb318c7b2022921fc',
        adaptation='FedAvg + SPIDER‡; reconstruction PDF pp.35-40',
        candidate_last_blocks=args.spider_layers,
        projector='all original parameters are candidates, including source SPIDER masking',
        frozen=['CLIP', 'earlier decoder blocks', 'token embeddings', 'final RMSNorm', 'lm_head'],
        anchor='immutable initial pretrained LLaVA-Med candidate weights across all FL rounds',
        importance='per-tensor sigmoid(zscore(abs(value))), sample std; zeros -> 0, constants -> 0.5',
        gradients='signed clipped sum, reset each local round; source code, not paper EMA 0.85',
        mask='G>I: G/(G+I); divide by positive mean, clamp to 1; else 0',
        update='AdamW followed by M*w_updated+(1-M)*w_pretrained every step',
        optimizer='torch.optim.AdamW', lr=args.lr, projector_lr=args.spider_projector_lr,
        betas=[args.adam_beta1, args.adam_beta2], eps=args.adam_epsilon,
        weight_decay=args.weight_decay, decay_exclusions=['norm weights', 'bias'],
        max_grad_norm=args.spider_max_grad_norm, scheduler=args.spider_scheduler,
        warmup_ratio=args.warmup_ratio, schedule_rounds=args.iters,
        schedule_unit='per-client cumulative updates across communication rounds',
        optimizer_state='fresh per local round, shared within round; explicit FL adaptation',
        precision='nonquantized BF16 forward; FP32 master weights, moments, gradient sums and masks',
        loss='causal answer token cross entropy',
        aggregation='all candidate tensors including masked-back values; train-QA-count FedAvg',
        evaluation='G=P after broadcast; unseen VQA-RAD inference only',
        communication='dense candidate tensors; private masks and gradients never transmitted',
        train_sample_counts=list(getattr(args, 'train_sample_counts', [])),
    )


def lr_scale(step, total, warmup, schedule):
    if step < warmup:
        return step / max(1, warmup)
    progress = min(1., max(0., (step - warmup) / max(1, total - warmup)))
    if schedule == 'linear':
        return 1. - progress
    if schedule == 'cosine':
        return .5 * (1 + math.cos(math.pi * progress))
    if schedule == 'constant':
        return 1.
    raise ValueError('Unknown SPIDER scheduler')


class spider_vlm(fedavg_vlm):
    def __init__(self, args):
        args.vlm_mode = 'spider'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('SPIDER benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        self.pretrained_anchor = _cpu_snapshot(self.server_adapter)
        self.selected = tuple(self.gpu_models[0]._selected_decoder_blocks)
        self.completed_rounds = 0
        self.prepared_round = -1
        self.client_rounds = [-1] * args.n_clients
        self.steps_per_round = None
        self.train_stats = {}
        # No local optimizer/gradient history survives a round boundary.
        self.gpu_optimizers.clear()
        self.client_opt_states = [None] * args.n_clients
        self.client_adapters = [dict(self.server_adapter) for _ in range(args.n_clients)]

    def prepare_round(self, round_idx, train_loaders):
        if round_idx != self.completed_rounds:
            raise ValueError('SPIDER round does not match checkpoint progress')
        if (len(train_loaders) != self.args.n_clients or any(
                loader is None or len(loader) == 0 or len(loader.dataset) != self.args.train_sample_counts[cid]
                for cid, loader in enumerate(train_loaders))):
            raise ValueError('SPIDER requires the unchanged visible training clients')
        steps = [len(loader) for loader in train_loaders]
        if self.steps_per_round is not None and steps != self.steps_per_round:
            raise ValueError('SPIDER training batch counts changed during resume')
        self.steps_per_round = steps
        if self.prepared_round != round_idx:
            self.train_stats = {}
        self.prepared_round = round_idx

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if (round_idx != self.completed_rounds or round_idx != self.prepared_round
                or self.client_rounds[cid] == round_idx or local_steps is not None
                or len(dataloader) != self.steps_per_round[cid]
                or len(dataloader.dataset) != self.args.train_sample_counts[cid]):
            raise ValueError('SPIDER needs one complete epoch for each prepared client/round')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                model = self.gpu_models[gpu_id]
                model.load_trainable_state_dict(self.server_adapter)
                optimizer = SpiderAdamW(model, self.pretrained_anchor, lr=self.args.lr,
                    projector_lr=self.args.spider_projector_lr,
                    betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon,
                    weight_decay=self.args.weight_decay, max_grad_norm=self.args.spider_max_grad_norm)
                total = self.args.iters * len(dataloader)
                warmup = math.ceil(self.args.warmup_ratio * total)
                stats = train_spider(model, dataloader, optimizer, self.selected,
                    lambda step: lr_scale(round_idx * len(dataloader) + step, total,
                                          warmup, self.args.spider_scheduler))
                self.client_adapters[cid] = model.trainable_state_dict()
                self.train_stats[cid] = stats
                self.client_rounds[cid] = round_idx
                self._record_upload(cid)
                del optimizer
            finally:
                self._finish_memory_tracking(cid, devices)
        return stats['task_loss'], 0.

    def server_aggre(self):
        if self.client_rounds != [self.completed_rounds] * self.args.n_clients:
            raise ValueError('SPIDER cannot aggregate an incomplete round')
        # Plain FedAvg; never divide by mask support or average mask scores.
        super().server_aggre()
        self.completed_rounds += 1

    def _validate_candidate_state(self, state):
        if (not isinstance(state, dict) or state.keys() != self.pretrained_anchor.keys()
                or any(not torch.is_tensor(state[k]) or state[k].shape != v.shape
                       or state[k].dtype != v.dtype for k, v in self.pretrained_anchor.items())):
            raise ValueError('Incompatible SPIDER candidate checkpoint')

    def load_server_adapter(self, state):
        self._validate_candidate_state(state)
        self.server_adapter = dict(state)
        for model in self.gpu_models.values():
            model.load_trainable_state_dict(state)

    def load_client_adapter(self, cid, state):
        self._validate_candidate_state(state)
        # Preserve shared CPU storage for post-broadcast states on resume.
        self.client_adapters[cid] = dict(state)

    def experiment_metadata(self):
        return dict(recipe=spider_config(self.args), selected_decoder_indices=list(self.selected),
                    parameters=self.parameter_metrics(),
                    params_interpretation='full candidate gradient/optimizer budget; masks are elementwise allocation')

    def round_record(self):
        return dict(round=self.completed_rounds, clients=copy.deepcopy(self.train_stats),
                    efficiency=self.efficiency_snapshot())

    def training_state_dict(self):
        if self.client_rounds != [self.completed_rounds - 1] * self.args.n_clients:
            raise ValueError('SPIDER checkpoints require a completed round boundary')
        return dict(version=SPIDER_PROTOCOL, anchor=dict(self.pretrained_anchor),
                    completed_rounds=self.completed_rounds, steps_per_round=self.steps_per_round,
                    selected=list(self.selected), train_stats=copy.deepcopy(self.train_stats),
                    rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                             python=random.getstate(),
                             cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []))

    def validate_training_state(self, state):
        if (not state or state.get('version') != SPIDER_PROTOCOL
                or state.get('selected') != list(self.selected)
                or type(state.get('completed_rounds')) is not int
                or not 0 <= state['completed_rounds'] <= self.args.iters
                or not {'torch', 'numpy', 'python', 'cuda'} <= state.get('rng', {}).keys()):
            raise ValueError('Invalid SPIDER training checkpoint')
        anchor = state.get('anchor', {})
        if (anchor.keys() != self.pretrained_anchor.keys() or any(
                not torch.is_tensor(anchor[k]) or not torch.equal(v, anchor[k])
                for k, v in self.pretrained_anchor.items())):
            raise ValueError('SPIDER pretrained anchor differs from the initial checkpoint')
        steps = state.get('steps_per_round')
        if state['completed_rounds'] and (not isinstance(steps, list)
                or len(steps) != self.args.n_clients or any(type(s) is not int or s < 1 for s in steps)):
            raise ValueError('Invalid SPIDER schedule checkpoint')
        if state['rng']['cuda'] and len(state['rng']['cuda']) != torch.cuda.device_count():
            raise ValueError('SPIDER resume requires the same GPU count')

    def load_training_state_dict(self, state):
        self.validate_training_state(state)
        self.completed_rounds = state['completed_rounds']
        self.client_rounds = [self.completed_rounds - 1] * self.args.n_clients
        self.prepared_round = -1
        self.steps_per_round = copy.deepcopy(state['steps_per_round'])
        self.train_stats = copy.deepcopy(state.get('train_stats', {}))
        rng = state['rng']
        torch.set_rng_state(rng['torch'])
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
        if rng['cuda']:
            torch.cuda.set_rng_state_all(rng['cuda'])
