"""Dense QA-weighted FedAvg over the final two blocks and full Projector."""
from alg.VLM.unified import FederatedVLM
from network.VLM.fedspu import BLOCK_NAMES,VISION_BLOCK_NAMES,visual_block_info
from network.VLM.unified_selective import block_index,visual_block_index
from util.vlm.selective_protocol import contract


class FedAvgLast2(FederatedVLM):
    def __init__(self,args,model,train_counts):
        if args.alg!='fedavglast2_vlm':raise ValueError('FedAvgLast2 requires fedavglast2_vlm')
        contract(args)
        depth=len(model.hf_model.model.layers)
        if depth<2:raise ValueError('Last2 requires at least two decoder blocks')
        self.blocks=tuple(range(depth-2,depth))
        _,_,visual_count,prefix=visual_block_info(model.hf_model,depth)
        self.visual_blocks=tuple(range(max(0,visual_count-2),visual_count))
        expected={f'hf_model.model.layers.{i}.{name}' for i in self.blocks for name in BLOCK_NAMES}
        expected.update(f'hf_model.{prefix}{i}.{name}' for i in self.visual_blocks for name in VISION_BLOCK_NAMES)
        expected.update(f'hf_model.model.mm_projector.{name}' for name in ('0.weight','0.bias','2.weight','2.bias'))
        actual={name for name,p in model.named_parameters() if p.requires_grad}
        if actual!=expected:
            raise ValueError('Last2 trains exactly the final two effective blocks in each encoder and the full Projector')
        super().__init__(args,model,train_counts)

    def experiment_contract(self):return contract(self.args)

    def parameter_branches(self):
        return {'physical_model_reused':True,'fixed_blocks':list(self.blocks),'fixed_visual_blocks':list(self.visual_blocks),
                'upload':{'parameters':list(self.params),'shared':True,'projector':'complete'},
                'personal':'same broadcast global model; P=G'}

    def efficiency(self):
        result=super().efficiency()
        total=result['trainable_parameters']
        llm=sum(p.numel() for name,p in self.params.items() if block_index(name) is not None)
        vision=sum(p.numel() for name,p in self.params.items() if visual_block_index(name) is not None)
        result.update(LLM_parameters=llm,vision_parameters=vision,projector_parameters=total-llm-vision,
            physical_trainable_parameters=total,gradient_candidate_parameters=total,
            inference_trainable_parameters=total,inference_params=result['params'],
            activity={'fixed_blocks':list(self.blocks),'fixed_visual_blocks':list(self.visual_blocks),'active_update_parameters_per_round':total,
                'cumulative_global_parameters':total if self.completed_rounds else 0,
                'client_cumulative_parameters':{c:total if self.steps[c] else 0 for c in self.counts},
                'probe_costs':{},'teacher_forward_QA':0})
        return result

    def validate_state_dict(self,state):
        super().validate_state_dict(state)
        if set(state['communication'])!={'upload','download','evaluation_upload','evaluation_download'}:
            raise ValueError('Last2 does not communicate layer scores, indices or private state')
