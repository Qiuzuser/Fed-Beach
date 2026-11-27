"""FedLastK-SAM: sample-weighted FedAvg of encoder6 + decoder2 + full neck."""
from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_lastk import (
    DECODER_LAST_K, ENCODER_LAST_K, SCOPE_VERSION, configure_fedlastk,
)
from util.sam.protocol import is_unified


class FedLastKSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': .1,
                      'lastk_encoder_k': ENCODER_LAST_K, 'lastk_decoder_k': DECODER_LAST_K}
    fingerprint_keys = ('lastk_encoder_k', 'lastk_decoder_k')
    has_private_params = False
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        if not is_unified(args):
            raise ValueError('FedLastK-SAM requires the unified mask0 recipe')
        super().__init__(args, train_sizes)

    def build_model(self, args):
        return configure_fedlastk(super().build_model(args), args.lastk_encoder_k, args.lastk_decoder_k)

    def _scope_contract(self):
        return {'version': SCOPE_VERSION,
                'encoder_last_k': self.args.lastk_encoder_k,
                'decoder_last_k': self.args.lastk_decoder_k,
                'connector': 'image_encoder.neck; complete pretrained parameters',
                'decoder_outside_selected_blocks': 'frozen', 'output': 'native_mask0',
                'trainable_parameters': {n: list(p.shape) for n, p in self.model.named_parameters()
                                         if p.requires_grad}}

    def state_dict(self):
        return {**super().state_dict(), 'lastk_contract': self._scope_contract()}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get('lastk_contract') != self._scope_contract():
            raise ValueError('FedLastK checkpoint has a different block/connector parameter scope')
        super().load_state_dict(state)
