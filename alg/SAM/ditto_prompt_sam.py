"""Ditto–VPT-SAM: independent global/private eight-token prompt branches.

The frozen model is shared in memory. Each inference uses one complete prompt
set; global and private prompts are never concatenated or added together.
"""
from alg.SAM.ditto_sam import DittoSAMMixin
from alg.SAM.fedvpt_sam import FedVPTSAM


class DittoPromptSAM(DittoSAMMixin, FedVPTSAM):
    default_hparams = {**FedVPTSAM.default_hparams, 'ditto_lambda': 1.}
    fingerprint_keys = (*FedVPTSAM.fingerprint_keys, 'ditto_lambda')
    version = 'sam_ditto_prompt_mask0_v1'

    def _ditto_structure_contract(self):
        return {'paradigm': 'prompt', 'encoder_prompt_tokens': self.args.prompt_tokens,
                'decoder_prompt_tokens': self.args.decoder_prompt_tokens,
                'prompt_dropout': self.args.prompt_dropout,
                'branch_combination': 'exclusive; eight effective tokens per position',
                'initialization': 'paired FedVPT Normal(0,0.02); independent branch storage',
                'insertion': 'all image blocks VPT-deep; decoder input suffix'}
