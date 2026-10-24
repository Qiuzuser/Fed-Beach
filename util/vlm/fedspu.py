"""Packed original-coordinate AdamW and bit-packed CPU activity bookkeeping."""
import math
import numpy as np
import torch


def index_tuple(coordinates):
    return (coordinates[0][:,None],coordinates[1]) if len(coordinates)==2 else coordinates


def gather(value,coordinates):
    return value if coordinates is None else value[index_tuple(coordinates)]


@torch.no_grad()
def scatter(value,coordinates,update):
    if coordinates is None:value.copy_(update)
    else:value[index_tuple(coordinates)]=update


class RoundMaskedAdamW:
    """One-round optimizer workspaces, not model modules or extra forward weights.

    Autograd still differentiates the full network. Post-accumulate hooks retain
    only active FP32 gradients and release each dense leaf gradient immediately.
    Inactive original weights never enter AdamW and are never written by step().
    """
    def __init__(self,parameters,coordinates,lr,device=None):
        self.parameters=parameters;self.coordinates=coordinates;self.handles=[]
        if set(coordinates)-set(parameters):raise ValueError('Unknown optimizer coordinate layout')
        if any(p.dtype!=torch.float32 or not p.requires_grad for p in parameters.values()):
            raise ValueError('FedSPU original trainable masters must be FP32')
        self.active={n:torch.nn.Parameter(gather(p.detach(),coordinates.get(n)).to(
            device=device or p.device,copy=True)) for n,p in parameters.items()}
        self.optimizer=torch.optim.AdamW(self.active.values(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        for name,p in parameters.items():
            p.grad=None
            def collect(parameter,name=name):
                gradient=gather(parameter.grad.detach(),self.coordinates.get(name)).to(
                    device=self.active[name].device,dtype=torch.float32)
                if self.active[name].grad is None:self.active[name].grad=gradient.clone()
                else:self.active[name].grad.add_(gradient)
                parameter.grad=None
            self.handles.append(p.register_post_accumulate_grad_hook(collect))

    @torch.no_grad()
    def step(self,valid_tokens,lr):
        if valid_tokens<1 or not math.isfinite(lr) or lr<0:raise ValueError('Invalid local step')
        for p in self.active.values():
            if p.grad is not None:
                if p.grad.dtype!=torch.float32:raise ValueError('Accumulated gradients must be FP32')
                p.grad.div_(valid_tokens)
        norm=torch.nn.utils.clip_grad_norm_(list(self.active.values()),1.,error_if_nonfinite=True)
        self.after_gradient_normalization()
        for group in self.optimizer.param_groups:group['lr']=lr
        self.optimizer.step()
        self.after_optimizer_step()
        for name,p in self.parameters.items():
            scatter(p,self.coordinates.get(name),self.active[name].detach().to(p.device))
        self.optimizer.zero_grad(set_to_none=True)
        return float(norm)

    def after_gradient_normalization(self):
        """Optional local rule after token normalization and joint clipping."""

    def after_optimizer_step(self):
        """Optional local rule before writing the original model parameters."""

    def state_bytes(self):
        return sum(t.numel()*t.element_size() for state in self.optimizer.state.values()
                   for t in state.values() if torch.is_tensor(t))

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        for p in self.parameters.values():p.grad=None


_POPCOUNT=np.asarray([n.bit_count() for n in range(256)],dtype=np.uint8)


def coverage_count(bits):return int(_POPCOUNT[bits.numpy()].sum(dtype=np.int64))


def update_coverage(store,name,shape,coordinates):
    # At most one original tensor's dense CPU mask exists at a time.
    mask=np.zeros(shape,dtype=np.bool_)
    indices=tuple(i.numpy() for i in coordinates)
    mask[np.ix_(*indices) if len(indices)==2 else indices]=True
    packed=np.packbits(mask.reshape(-1),bitorder='little')
    if name not in store:store[name]=torch.zeros(len(packed),dtype=torch.uint8)
    previous=store[name].numpy()
    added=int(_POPCOUNT[np.bitwise_and(packed,np.bitwise_not(previous))].sum(dtype=np.int64))
    np.bitwise_or(previous,packed,out=previous)
    return added
