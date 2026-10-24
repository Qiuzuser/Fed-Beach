"""FedSAv2: FedSA parameter sharing with the FedAvg+LoRA AdamW recipe.

Only A is aggregated. B and the output head stay private. AdamW, decay groups,
warmup/linear decay and clipping delegate to the existing FedAvg+LoRA code.
G/U defaults to a validation-selected private head with only B averaged. All
averaged weights are working copies, outside global_state/private_states.
"""
import math

import torch

from alg.SAM.fedavglora_sam import FedAvgLoRASAM
from alg.SAM.fedsalora_sam import FedSALoRASAM
from util.sam.metrics import evaluate


class FedSAv2SAM(FedSALoRASAM):
    default_hparams = {**FedAvgLoRASAM.default_hparams, 'fedsa_global_head': 'val_select'}
    fingerprint_keys = (*FedAvgLoRASAM.fingerprint_keys, 'fedsa_global_head')
    save_personal_best = True

    def __init__(self, args, train_sizes):
        if args.fedsa_global_head not in ('mean', 'val_select'):
            raise ValueError('FedSAv2 requires an explicit --fedsa_global_head: mean or val_select')
        if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio < 1:
            raise ValueError('warmup_ratio must be in [0,1)')
        if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
            raise ValueError('max_grad_norm must be finite and positive')
        super().__init__(args, train_sizes)
        self.selected_global_head = None

    def make_optimizer(self):
        return FedAvgLoRASAM.make_optimizer(self)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        return FedAvgLoRASAM.before_step(self, optimizer, round_idx, step, steps_per_round)

    def _mean_B(self):
        states = list(self.private_states.values())
        return {name: torch.stack([s[name] for s in states]).mean(0)
                for name in states[0] if '.lora_B' in name}

    def prepare_evaluation(self, val_loaders, device, class_names):
        """Select a single unaveraged head for G/U using visible validation only.

        Mean mode has precisely v1's global-model definition. Selection mode
        uses the same chosen head for every G domain and for U; it never picks
        a head from test/U labels and never writes averaged B into client state.
        """
        if self.args.fedsa_global_head == 'mean':
            return {'head_policy': 'mean'}
        if set(val_loaders) != set(self.private_states):
            raise ValueError('global head selection requires exactly the visible validation clients')
        mean_B = self._mean_B()
        self._load(self.global_state)
        self._load(mean_B)
        scores = {}
        for candidate in sorted(self.private_states):
            self._load({n: t for n, t in self.private_states[candidate].items() if n.startswith('head.')})
            scores[candidate] = sum(evaluate(self.model, loader, device, class_names)['dice']
                                    for loader in val_loaders.values()) / len(val_loaders)
            if not math.isfinite(scores[candidate]):
                raise FloatingPointError('non-finite validation score for global head selection')
        self.selected_global_head = max(sorted(scores), key=scores.get)
        return {'head_policy': 'val_select', 'selected_head_client': self.selected_global_head,
                'candidate_validation_scores': scores}

    def global_model(self):
        if self.args.fedsa_global_head == 'mean':
            return super().global_model()
        if self.selected_global_head not in self.private_states:
            raise RuntimeError('select the G/U head on visible validation before evaluating')
        self._load(self.global_state)
        self._load(self._mean_B())
        self._load({n: t for n, t in self.private_states[self.selected_global_head].items()
                    if n.startswith('head.')})
        return self.model

    def state_dict(self):
        return {**super().state_dict(), 'selected_global_head': self.selected_global_head}

    def load_state_dict(self, state):
        self.selected_global_head = state.get('selected_global_head')
        super().load_state_dict(state)
