"""Gradient probing and the released SPIDER importance rule in FP32."""
import torch

from network.VLM.unified_selective import block_index
from network.VLM.spider_vlm import importance,selection_mask
from util.vlm.fedspu import RoundMaskedAdamW


class LayerGradientProbe:
    """Independent microbatch gradient norms, releasing each dense leaf gradient.

    Each loss must be mean answer-token CE. The probe never creates an optimizer
    or updates a parameter; scores sum squared norms over a full train epoch.
    """
    def __init__(self,parameters,depth,device):
        self.scores=torch.zeros(depth,device=device,dtype=torch.float32)
        self.handles=[];self.parameters=parameters
        for name,p in parameters.items():
            p.grad=None
            index=block_index(name)
            def collect(parameter,index=index):
                gradient=parameter.grad
                if gradient.dtype!=torch.float32 or not torch.isfinite(gradient).all():
                    raise FloatingPointError('Invalid FP32 layer probe gradient')
                if index is not None:self.scores[index].add_(gradient.square().sum())
                parameter.grad=None
            self.handles.append(p.register_post_accumulate_grad_hook(collect))

    def close(self):
        for h in self.handles:h.remove()
        for p in self.parameters.values():p.grad=None
        self.handles.clear()


class SpiderRoundAdamW(RoundMaskedAdamW):
    """Fresh per-round AdamW plus signed clipped gradient sum and fixed anchor.

    Workspaces, moments, sums, ranks and masks are FP32. Explicit direct_names
    receive ordinary AdamW without importance, masks or anchor interpolation.
    """
    def __init__(self,parameters,anchor,lr,device=None,direct_names=()):
        direct_names=set(direct_names)
        if not direct_names<=set(parameters) or set(parameters)-direct_names!=set(anchor):
            raise ValueError('SPIDER anchor scope differs')
        super().__init__(parameters,{},lr,device)
        self.anchor={n:v.detach().to(device=self.active[n].device,dtype=torch.float32,copy=True) for n,v in anchor.items()}
        self.ranks={n:importance(v) for n,v in self.anchor.items()}
        self.grad_sums={n:torch.zeros_like(self.active[n]) for n in self.anchor}
        self.last_mask_stats={}

    def after_gradient_normalization(self):
        for name in self.anchor:
            p=self.active[name]
            if p.grad is None:raise RuntimeError('SPIDER candidate has no task gradient: '+name)
            self.grad_sums[name].add_(p.grad)

    def after_optimizer_step(self):
        for name in self.anchor:
            p=self.active[name]
            mask=selection_mask(self.ranks[name],importance(self.grad_sums[name]))
            p.mul_(mask).add_(self.anchor[name]*(1.-mask))
            self.last_mask_stats[name]={'elements':mask.numel(),'selected':int(torch.count_nonzero(mask)),
                                       'mean_weight':float(mask.mean())}

    def auxiliary_bytes(self):
        return sum(v.numel()*v.element_size() for state in (self.anchor,self.ranks,self.grad_sums) for v in state.values())
