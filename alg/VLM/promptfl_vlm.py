"""PromptFL-LLaVA: input soft prompts, official SGD/epoch schedule/equal mean.

Reference: PEILab-Federated-Learning/PromptFL, da401e7896d2df5e4a794a58f37d108c5d05237b.
The CLIP classification method is adapted to generative VQA; no private prompts.
"""
import copy

import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavglora_vlm import fedavglora_vlm
from util.common.prompt_schedule import PromptWarmupCosineLR
from util.vlm.training import train_vlm


PROMPTFL_PROTOCOL = 'promptfl_llava_input_sgd_epoch_cosine_fp32_prompt_v1'


def promptfl_config(args):
    return {
        'implementation': PROMPTFL_PROTOCOL,
        'reference': 'PEILab-Federated-Learning/PromptFL@da401e7896d2df5e4a794a58f37d108c5d05237b',
        'adaptation': 'CLIP PromptFL to federated LLaVA-Med causal VQA',
        'trainable': 'only a shared (n_prompt, LLM hidden_size) input embedding prefix',
        'frozen': ['CLIP vision encoder', 'mm_projector', 'all original Mistral parameters'],
        'n_prompt': args.n_prompt, 'initialization': 'Normal(mean=0, std=0.02)',
        'position': 'before the complete multimodal sequence, including BOS',
        'loss': 'causal cross entropy on answer tokens; prompt/image/question labels ignored',
        'optimizer': 'torch.optim.SGD', 'lr': args.lr,
        'momentum': 0.9, 'weight_decay': args.weight_decay,
        'dampening': 0, 'nesterov': False, 'max_grad_norm': None,
        'scheduler': 'one constant warmup epoch + cosine; WARMUP_RECOUNT=True',
        'warmup_lr': args.prompt_warmup_lr, 'warmup_epochs': 1,
        'schedule_epochs': args.iters * args.local_epochs, 'schedule_unit': 'client local epoch',
        'optimizer_state': 'independent per client, retained across rounds and resume',
        'precision': 'non-quantized BF16 backbone/forward; FP32 master soft prompt and SGD state',
        'backbone_mode': 'eval; Mistral checkpoint dispatcher enabled during training',
        'aggregation': 'equal mean of current participating clients; prompt only',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


class promptfl_vlm(fedavglora_vlm):
    """Reuse isolated client snapshots/RNG checkpoints, with the PromptFL recipe."""
    TRAINING_STATE_VERSION = PROMPTFL_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'prompt'
        if args.local_epochs != 1:
            raise ValueError('PromptFL benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        for model in self.gpu_models.values():
            if {n for n, p in model.named_parameters() if p.requires_grad} != {'prompt_embeddings'}:
                raise ValueError('PromptFL must train only input soft prompt embeddings')
        self.client_scheduler_states = [None] * args.n_clients

    @property
    def client_weight(self):
        # Published utils.average_weights uses equal averaging, even if client
        # sample counts differ. This deliberately overrides FedAvg-LoRA weights.
        return [1. / self.args.n_clients] * self.args.n_clients

    def _make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.args.lr, momentum=0.9,
                               weight_decay=self.args.weight_decay,
                               dampening=0, nesterov=False)

    def _epoch_scheduler(self, cid, optimizer, round_idx):
        state = self.client_scheduler_states[cid]
        if state is None:
            if round_idx != 0:
                raise ValueError('Missing PromptFL epoch schedule state')
        elif state['last_epoch'] != round_idx:
            raise ValueError('PromptFL epoch schedule progress disagrees with round')
        scheduler = PromptWarmupCosineLR(
            optimizer, self.args.iters, self.args.prompt_warmup_lr)
        if state is not None:
            scheduler.load_state_dict(copy.deepcopy(state))
            # Construction sets warmup LR; restore the saved next-epoch rate.
            for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
                group['lr'] = lr
        return scheduler

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('PromptFL requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                optimizer = self.gpu_optimizers[gpu_id]
                scheduler = self._epoch_scheduler(cid, optimizer, round_idx)
                loss, acc = train_vlm(
                    self.gpu_models[gpu_id], dataloader, optimizer, f'cuda:{gpu_id}',
                    max_grad_norm=float('inf'), error_if_nonfinite=True)
                scheduler.step()  # Official PromptFL updates LR at the end of an epoch.
                self.client_scheduler_states[cid] = copy.deepcopy(scheduler.state_dict())
                self._save_client_from_gpu(cid, gpu_id)
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return loss, acc

    def server_aggre(self):
        if set(self.server_adapter) != {'prompt_embeddings'}:
            raise ValueError('PromptFL aggregates only prompt embeddings')
        super().server_aggre()

    def validate_training_state(self, state):
        if (not state or state.get('version') != self.TRAINING_STATE_VERSION
                or len(state.get('optimizers', [])) != self.args.n_clients
                or len(state.get('schedulers', [])) != self.args.n_clients
                or not {'torch', 'cuda', 'numpy', 'python'} <= state.get('rng', {}).keys()):
            raise ValueError('Missing/incompatible PromptFL optimizer/scheduler/RNG checkpoint')
        for opt, sched in zip(state['optimizers'], state['schedulers']):
            if not isinstance(opt, dict) or not {'state', 'param_groups'} <= opt.keys():
                raise ValueError('Invalid PromptFL optimizer checkpoint')
            if (not isinstance(sched, dict)
                    or sched.get('max_epochs') != self.args.iters
                    or sched.get('warmup_lr') != self.args.prompt_warmup_lr
                    or sched.get('base_lrs') != [self.args.lr]
                    or not isinstance(sched.get('last_epoch'), int)
                    or not 0 <= sched['last_epoch'] <= self.args.iters
                    or len(sched.get('_last_lr', [])) != 1):
                raise ValueError('Missing/incompatible PromptFL epoch schedule')
        cuda_states = state['rng']['cuda']
        if cuda_states and len(cuda_states) != torch.cuda.device_count():
            raise ValueError('PromptFL resume requires the same visible GPU count')
