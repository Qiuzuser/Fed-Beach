"""FedPGP-LLaVA: shared input prompt, private low-rank residual, frozen backbone."""
import copy

import torch

from alg.VLM.base_vlm import FedVLMBase
from alg.VLM.fedavglora_vlm import fedavglora_vlm
from util.vlm.training import eval_vlm


FEDPGP_PROTOCOL = 'fedpgp_llava_frozen_projector_post_image_causal_contrast_v1'
SHARED_KEY = 'fedpgp_prompt.sigma'
PRIVATE_KEYS = {'fedpgp_prompt.U', 'fedpgp_prompt.V'}


def fedpgp_config(args):
    return {
        'implementation': FEDPGP_PROTOCOL,
        'reference': 'FedPGP@d43045b33f42beb192e8ac7b2da0222bf6cec3e6',
        'source_config': 'federated_main.py defaults + configs/trainers/PLOT/vit_b16.yaml',
        'adaptation': 'N=1 input prompt; causal VQA with last pre-answer LLM feature contrast',
        'frozen': ['CLIP vision encoder', 'complete mm_projector', 'all original Mistral parameters'],
        'prompt': 'P_k = sigma + U_k @ V_k, inserted immediately after image tokens',
        'n_prompt': args.n_prompt, 'rank': args.fedpgp_rank, 'prompt_sets': 1,
        'initialization': 'independent Normal(0,0.02) U, V, sigma; both private factors nonzero',
        'optimizer': 'torch.optim.SGD', 'lr': args.lr, 'momentum': .9,
        'weight_decay': args.weight_decay, 'dampening': 0, 'nesterov': False,
        'scheduler': 'constant (official PLOT single_step with gamma=1)',
        'warmup': None, 'max_grad_norm': None,
        'optimizer_state': 'independent per client, retained across rounds and resume',
        'mu': args.fedpgp_mu, 'temperature': args.fedpgp_temp,
        'loss': 'personal answer CE + mu * CE([cos(anchor,global),cos(global,personal)]/temp,0)',
        'anchor': 'frozen LLaVA image/question context without soft tokens; no gold answer, no gradient',
        'feature': 'last context hidden state before first supervised answer token',
        'precision': 'non-quantized BF16 backbone/forward; FP32 prompt masters, momentum and contrast',
        'aggregation': 'sigma weighted by visible training QA counts; U/V never uploaded or broadcast',
        'G_U': 'sigma only', 'P': 'broadcast sigma + own U @ V',
        'train_sample_counts': list(getattr(args, 'train_sample_counts', [])),
    }


def train_fedpgp_vlm(model, loader, optimizer, device, mu=1., temperature=.5):
    model.set_prompt_training_mode()
    model._fedpgp_global = False
    totals = dict(task_loss=0., contrastive_loss=0., weighted_regularization=0., total_loss=0.)
    batches = 0
    for images, questions, answers in loader:
        optimizer.zero_grad(set_to_none=True)
        parts = model.forward_fedpgp_objective(images, questions, answers, device, mu, temperature)
        loss = parts['total_loss']
        if not torch.isfinite(loss).all():
            raise FloatingPointError('Non-finite FedPGP objective; round cannot be aggregated')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                      float('inf'), error_if_nonfinite=True)
        optimizer.step()
        for key in totals:
            totals[key] += parts[key].detach().item()
        batches += 1
    if not batches:
        raise ValueError('FedPGP requires a nonempty complete local epoch')
    return {key: value / batches for key, value in totals.items()}


class fedpgp_vlm(fedavglora_vlm):
    TRAINING_STATE_VERSION = FEDPGP_PROTOCOL

    def __init__(self, args):
        args.vlm_mode = 'fedpgp'
        self._sample_weights(args)
        if args.local_epochs != 1:
            raise ValueError('FedPGP benchmark requires one local epoch')
        FedVLMBase.__init__(self, args)
        expected = PRIVATE_KEYS | {SHARED_KEY}
        for model in self.gpu_models.values():
            if {n for n, p in model.named_parameters() if p.requires_grad} != expected:
                raise ValueError('FedPGP must train only sigma/U/V input prompt parameters')
        self.server_adapter = {SHARED_KEY: self.server_adapter[SHARED_KEY]}
        self.client_scheduler_states = [None] * args.n_clients
        self.last_train_components = {}

    def _make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.args.lr, momentum=.9,
                               weight_decay=self.args.weight_decay, dampening=0, nesterov=False)

    def client_train(self, cid, dataloader, round_idx, gpu_id=None, local_steps=None):
        if local_steps is not None or len(dataloader) == 0:
            raise ValueError('FedPGP requires a nonempty complete local epoch')
        gpu_id = cid % self.n_gpus if gpu_id is None else gpu_id
        with self.gpu_locks[gpu_id]:
            devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                parts = train_fedpgp_vlm(
                    self.gpu_models[gpu_id], dataloader, self.gpu_optimizers[gpu_id],
                    f'cuda:{gpu_id}', self.args.fedpgp_mu, self.args.fedpgp_temp)
                self._save_client_from_gpu(cid, gpu_id)
                self.last_train_components[cid] = parts
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, devices)
        return parts['total_loss'], 0.

    def _validate_state(self, state, global_only=False):
        expected = {SHARED_KEY} if global_only else PRIVATE_KEYS | {SHARED_KEY}
        if set(state) != expected:
            raise ValueError('FedPGP state must have sigma only on server and sigma/U/V on clients')
        for key in state:
            if state[key].shape != self.client_adapters[0][key].shape:
                raise ValueError(f'FedPGP parameter shape mismatch: {key}')

    def server_aggre(self):
        weights = self.client_weight
        if len(self.client_adapters) != len(weights):
            raise ValueError('FedPGP client count mismatch')
        self._validate_state(self.server_adapter, global_only=True)
        shared = torch.zeros_like(self.server_adapter[SHARED_KEY], dtype=torch.float32)
        for weight, state in zip(weights, self.client_adapters):
            self._validate_state(state)
            shared.add_(state[SHARED_KEY].float(), alpha=weight)
        self.server_adapter = {SHARED_KEY: shared}
        for state in self.client_adapters:
            state[SHARED_KEY] = shared.clone()  # U/V remain untouched and private.

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        return state[SHARED_KEY].numel(), sum(state[k].numel() for k in PRIVATE_KEYS)

    def communication_upload_bytes(self, cid):
        return self._state_bytes({SHARED_KEY: self.client_adapters[cid][SHARED_KEY]})

    def communication_download_bytes(self, cid):
        return self._state_bytes(self.server_adapter)

    def server_eval(self, dataloader, max_samples=None):
        with self.gpu_locks[0]:
            model = self.gpu_models[0]
            previous = model._fedpgp_global
            try:
                model._load_fedpgp_state(self.server_adapter, global_only=True)
                return eval_vlm(model, dataloader, 'cuda:0', max_samples=max_samples)
            finally:
                model._fedpgp_global = previous

    def load_server_adapter(self, state):
        self._validate_state(state, global_only=True)
        self.server_adapter = copy.deepcopy(state)
        for model in self.gpu_models.values():
            model._load_fedpgp_state(state, global_only=True)

    def load_client_adapter(self, cid, state):
        self._validate_state(state)
        super().load_client_adapter(cid, state)
