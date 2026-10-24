"""Prompt federation with private FedPGP factors and separately normalized contrast."""
import torch

from alg.VLM.unified import FederatedVLM
from util.vlm.protocol import cpu_copy
from util.vlm.prompt_protocol import contract


class FederatedPrompt(FederatedVLM):
    def __init__(self, args, model, train_counts):
        contract(args)
        super().__init__(args, model, train_counts)
        if (not any('mm_projector.' in n for n in self.params)
                or any(not n.startswith('prompt_bank.') and 'mm_projector.' not in n for n in self.params)):
            raise ValueError('Prompt v2 trains prompts and the complete shared Projector only')
        self.private_names = {'prompt_bank.U','prompt_bank.V'} if args.alg == 'fedpgp_vlm' else set()
        if not self.private_names <= self.params.keys():raise ValueError('Missing FedPGP private factors')
        self.shared_names = tuple(n for n in self.params if n not in self.private_names)
        self.global_state = {n:cpu_copy(self.params[n]) for n in self.shared_names}
        self.private = {c:{n:cpu_copy(self.params[n]) for n in self.private_names} for c in self.counts}
        self.auxiliary_gradients = {}
        self.auxiliary_samples = 0

    def experiment_contract(self):return contract(self.args)

    def aggregation_weight(self, client, name):
        # PromptFL's exception is for the shared prompt. A trainable Projector
        # follows the common sample-weighted shared-module rule.
        if self.args.alg == 'promptfl_vlm' and name.startswith('prompt_bank.'):
            return 1./len(self.counts)
        return super().aggregation_weight(client,name)

    def _load_client(self, client):
        super()._load_client(client)
        self.model.set_personal(True)

    def accumulate_auxiliary(self):
        value = self.model.pop_auxiliary()
        if value is None:return
        loss,samples = value
        if loss.dtype != torch.float32 or not torch.isfinite(loss) or samples < 1:
            raise FloatingPointError('Invalid FP32 prompt auxiliary loss')
        gradients = torch.autograd.grad(loss,tuple(self.params.values()),retain_graph=True,allow_unused=True)
        for (name,p),gradient in zip(self.params.items(),gradients):
            if gradient is None:continue
            if gradient.dtype != torch.float32:raise RuntimeError('Auxiliary accumulation must be FP32')
            if name not in self.auxiliary_gradients:self.auxiliary_gradients[name] = torch.zeros_like(p)
            self.auxiliary_gradients[name].add_(gradient.detach())
        self.auxiliary_samples += samples

    def _step(self, client, valid_tokens):
        if self.auxiliary_samples:
            # Base _step divides the combined buffer by answer-token count.
            # Rescaling here gives CE/N_tokens + auxiliary/N_QA exactly.
            ratio = valid_tokens/self.auxiliary_samples
            for name,gradient in self.auxiliary_gradients.items():
                parameter = self.params[name]
                if parameter.grad is None:parameter.grad = torch.zeros_like(parameter)
                parameter.grad.add_(gradient,alpha=ratio)
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        return super()._step(client,valid_tokens)

    def train_client(self, client, loader, round_idx):
        self.model.reset_loss_statistics()
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        result = super().train_client(client,loader,round_idx)
        stats = dict(self.model.loss_statistics)
        tokens = stats['answer_tokens']
        result['answer_loss'] = stats['answer_ce_sum']/tokens
        result['loss_components'] = {**stats,
            'answer_ce':stats['answer_ce_sum']/tokens,
            'contrast_per_QA':stats['contrast_sum']/stats['contrast_QA'] if stats['contrast_QA'] else 0.,
            'anchor_kl_per_token':stats['anchor_kl_sum']/tokens}
        return result

    def global_model(self, count_communication=False):
        self._load(self.global_state)
        self.model.set_personal(False)
        return self.model

    def personal_model(self, client):
        self._load(self.global_state);self._load(self.private[client])
        self.model.set_personal(True)
        return self.model

    def efficiency(self):
        result = super().efficiency()
        result['effective_prompt_tokens'] = 16
        result['shared_prompt_parameters'] = sum(self.params[n].numel() for n in self.shared_names if n.startswith('prompt_bank.'))
        result['projector_parameters'] = sum(p.numel() for n,p in self.params.items() if 'mm_projector.' in n)
        result['fixed_router_parameters'] = self.model.prompt_bank.route_keys.numel() if self.args.alg == 'trip_vlm' else 0
        result['fixed_teacher_projector_parameters'] = sum(p.numel() for p in self.model.reference_projector.parameters()) if self.model.reference_projector is not None else 0
        return result

    def state_dict(self):
        if self.auxiliary_gradients or self.auxiliary_samples:raise ValueError('Incomplete auxiliary accumulation window')
        state = super().state_dict()
        state['fixed_prompt_state'] = self.model.fixed_state()
        return state

    def load_state_dict(self, state):
        if 'fixed_prompt_state' not in state:raise ValueError('Missing fixed Prompt inference/reference state')
        self.model.load_fixed_state(state['fixed_prompt_state'])
        super().load_state_dict(state)
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        self.model.pop_auxiliary()
