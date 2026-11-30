"""FedAvg MMA++: token-normalized CE and QA-normalized scale consistency."""
import torch

from alg.VLM.unified_adapter import FedAvgAdapter


class FederatedMMAPlusPlus(FedAvgAdapter):
    def __init__(self,args,model,train_counts):
        if args.alg!='mmapp_vlm':raise ValueError('MMA++ trainer requires mmapp_vlm')
        super().__init__(args,model,train_counts)
        self.auxiliary_gradients = {}
        self.auxiliary_samples = 0

    def accumulate_auxiliary(self):
        value = self.model.pop_auxiliary()
        if value is None:return
        loss,samples = value
        if loss.dtype!=torch.float32 or not torch.isfinite(loss) or samples<1:
            raise FloatingPointError('Invalid FP32 MMA++ consistency loss')
        gradients = torch.autograd.grad(loss,tuple(self.params.values()),retain_graph=True,allow_unused=True)
        for (name,parameter),gradient in zip(self.params.items(),gradients):
            if gradient is None:continue
            if gradient.dtype!=torch.float32:raise RuntimeError('MMA++ consistency gradients must be FP32')
            if name not in self.auxiliary_gradients:self.auxiliary_gradients[name] = torch.zeros_like(parameter)
            self.auxiliary_gradients[name].add_(gradient.detach())
        self.auxiliary_samples += samples

    def _step(self,client,valid_tokens):
        if self.auxiliary_samples:
            ratio = valid_tokens/self.auxiliary_samples
            for name,gradient in self.auxiliary_gradients.items():
                parameter = self.params[name]
                if parameter.grad is None:parameter.grad = torch.zeros_like(parameter)
                parameter.grad.add_(gradient,alpha=ratio)
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        return super()._step(client,valid_tokens)

    def train_client(self,client,loader,round_idx):
        self.model.reset_loss_statistics()
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        result = super().train_client(client,loader,round_idx)
        stats = dict(self.model.loss_statistics)
        tokens,qa = stats['answer_tokens'],stats['consistency_QA']
        ce = stats['answer_ce_sum']/tokens
        visual,text = stats['visual_consistency_sum']/qa,stats['text_consistency_sum']/qa
        result['answer_loss'] = ce
        result['loss_components'] = {**stats,'answer_ce':ce,'visual_consistency_per_QA':visual,
            'text_consistency_per_QA':text,'total':ce+self.model.consistency_weight*(visual+text)}
        return result

    def efficiency(self):
        result = super().efficiency()
        result.update(training_decoder_branches=1+int(self.model.consistency_weight>0),
            reference_context_only=True,
            extra_reference_model_parameters=0,
            vision_adapters=sum(entry.get('kind')=='shared_visual_adapter' for entry in self.model.layout),
            training_vision_branches=1+int(self.model.consistency_weight>0),
            shared_bottleneck_parameters=sum(p.numel() for n,p in self.params.items() if '.shared_projection.' in n),
            inference_scale=self.model.inference_scale)
        return result

    def state_dict(self):
        if self.auxiliary_gradients or self.auxiliary_samples or self.model.pending_auxiliary is not None:
            raise ValueError('Incomplete MMA++ consistency accumulation window')
        return super().state_dict()

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.auxiliary_gradients.clear();self.auxiliary_samples = 0
        self.model.reset_loss_statistics()
