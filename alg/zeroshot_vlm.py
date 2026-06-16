"""Zero-shot VLM baseline: no training, pure inference.

Eval is handled by the base class (server_eval / client_eval load the empty
zeroshot adapter — i.e. the untouched base model — onto gpu_models[0]).
"""

from alg.base_vlm import FedVLMBase


class zeroshot_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'zeroshot'
        super().__init__(args)

    def client_train(self, cid, dataloader, round_idx, gpu_id=None):
        return 0.0, 0.0

    def server_aggre(self):
        pass
