"""BLEND: aggregate shared vision/language Adapters and Projector, retain private projection Adapter."""
from alg.VLM.unified import FederatedVLM
from util.vlm.adapter_protocol import contract
from util.vlm.protocol import cpu_copy


class FederatedBLEND(FederatedVLM):
    def __init__(self,args,model,train_counts):
        contract(args)
        super().__init__(args,model,train_counts)
        self.private_names = {n for n in self.params if n.startswith('private_adapter.')}
        if not self.private_names or any(not n.startswith('private_adapter.') and '.adapter.' not in n
                                        and 'mm_projector.' not in n for n in self.params):
            raise ValueError('BLEND trains shared Adapters/Projector and one private projection Adapter only')
        self.shared_names = tuple(n for n in self.params if n not in self.private_names)
        self.global_state = {n:cpu_copy(self.params[n]) for n in self.shared_names}
        self.private = {c:{n:cpu_copy(self.params[n]) for n in self.private_names} for c in self.counts}

    def experiment_contract(self):return contract(self.args)

    def _load_client(self,client):
        super()._load_client(client)
        self.model.set_personal(True)

    def train_client(self,client,loader,round_idx):
        self.model.reset_loss_statistics()
        result = super().train_client(client,loader,round_idx)
        stats = dict(self.model.loss_statistics)
        tokens = stats['answer_tokens']
        result['loss_components'] = {**stats,'anchor_ce':stats['anchor_ce_sum']/tokens,
                                    'fusion_ce':stats['fusion_ce_sum']/tokens,'total':stats['answer_ce_sum']/tokens}
        return result

    def global_model(self,count_communication=False):
        self._load(self.global_state)
        self.model.set_personal(False)
        return self.model

    def personal_model(self,client):
        self._load(self.global_state);self._load(self.private[client])
        self.model.set_personal(True)
        return self.model

    def parameter_branches(self):
        return {'physical_model_reused':True,
                'shared':{'parameters':list(self.shared_names),'projector':'complete'},
                'personal':{'parameters':sorted(self.private_names),'storage':'one retained copy per visible client',
                            'projector':'uses broadcast shared Projector'}}

    def efficiency(self):
        result = super().efficiency()
        result.update(shared_adapter_parameters=sum(self.params[n].numel() for n in self.shared_names if '.adapter.' in n),
                      projector_parameters=sum(p.numel() for n,p in self.params.items() if 'mm_projector.' in n),
                      private_projection_adapter_parameters_per_client=sum(self.params[n].numel() for n in self.private_names),
                      training_decoder_branches=2,training_visual_encoding_shared=True,
                      global_inference_trainable_parameters=result['shared_parameters'],
                      personal_inference_trainable_parameters=result['trainable_parameters'],
                      physical_trainable_parameters=result['trainable_parameters'])
        return result
