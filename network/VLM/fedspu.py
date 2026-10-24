"""Original Mistral parameters with FedSPU neuron endpoints; no added modules."""
import hashlib
import math

import torch
from torch import nn

from network.VLM.unified import UnifiedLLaVA


BLOCK_NAMES = ('self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
               'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight',
               'mlp.down_proj.weight', 'input_layernorm.weight', 'post_attention_layernorm.weight')


def apply_fedspu_scope(model, method, seed, expected_layers=32):
    if method != 'fedspu_vlm' or len(model.model.layers) != expected_layers:
        raise ValueError('FedSPU requires the expected complete Mistral decoder')
    projector = model.model.mm_projector
    hidden, visual = model.config.hidden_size, model.config.mm_hidden_size
    if (not isinstance(projector, nn.Sequential) or len(projector)!=3
            or not isinstance(projector[0],nn.Linear) or not isinstance(projector[1],nn.GELU)
            or not isinstance(projector[2],nn.Linear)
            or (projector[0].in_features,projector[0].out_features)!=(visual,hidden)
            or (projector[2].in_features,projector[2].out_features)!=(hidden,hidden)
            or projector[0].bias is None or projector[2].bias is None):
        raise ValueError('FedSPU requires the complete pretrained GELU Projector including biases')
    if expected_layers==32 and (hidden,visual)!=(4096,1024):
        raise ValueError('Formal FedSPU requires Mistral-7B and CLIP ViT-L/14')
    for block in model.model.layers:
        if set(dict(block.named_parameters()))!=set(BLOCK_NAMES):
            raise ValueError('Unexpected original Decoder Block parameter layout')
    reference=sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    model.model.layers.requires_grad_(True)
    projector.requires_grad_(True)
    for p in model.parameters():
        p.data=p.data.to(dtype=torch.float32 if p.requires_grad else torch.bfloat16)
    layout=[{'block':i,'parameters':[f'model.layers.{i}.{n}' for n in BLOCK_NAMES]}
            for i in range(len(model.model.layers))]
    return reference,layout


class FedSPULLaVA(UnifiedLLaVA):
    layout_kind='original_decoder_candidates'

    def __init__(self,args,native_model=None,tokenizer=None,processor=None):
        super().__init__(args,native_model,tokenizer,processor,scope_factory=apply_fedspu_scope)


class MistralNeuronSelector:
    """Residual channels tied across blocks, Q/K/V head channels, paired SwiGLU units.

    Full attention/GQA and residual operations remain intact. These ties define
    *which original coordinates update*, never a pruned forward network.
    """
    version='mistral_fedspu_neuron_endpoints_v1'
    prefix='hf_model.model.layers.'

    def __init__(self,model,target_fraction=2/32):
        if not math.isfinite(target_fraction) or not 0<target_fraction<=1:
            raise ValueError('spu_target_fraction must be in (0,1]')
        config=model.hf_model.config
        self.dim=config.hidden_size
        self.heads=config.num_attention_heads
        self.kv_heads=config.num_key_value_heads
        self.head_dim=self.dim//self.heads
        if self.dim%self.heads or self.heads%self.kv_heads:
            raise ValueError('Invalid Mistral GQA dimensions')
        blocks=model.hf_model.model.layers
        self.hidden=[b.mlp.gate_proj.out_features for b in blocks]
        self.shapes={n:tuple(p.shape) for n,p in model.named_parameters() if n.startswith(self.prefix)}
        self.always_names=tuple(n for n,p in model.named_parameters() if p.requires_grad and n not in self.shapes)
        if not self.always_names or any('mm_projector.' not in n for n in self.always_names):
            raise ValueError('Only the complete Projector is always active')
        self.always_count=sum(p.numel() for n,p in model.named_parameters() if n in self.always_names)
        expected={}
        for i,h in enumerate(self.hidden):
            dimensions=((self.dim,self.dim),(self.kv_heads*self.head_dim,self.dim),
                (self.kv_heads*self.head_dim,self.dim),(self.dim,self.dim),
                (h,self.dim),(h,self.dim),(self.dim,h),(self.dim,),(self.dim,))
            expected.update({f'{self.prefix}{i}.{n}':s for n,s in zip(BLOCK_NAMES,dimensions)})
        if self.shapes!=expected:raise ValueError('Unsupported Mistral attention, SwiGLU or RMSNorm layout')
        self.candidate_count=sum(math.prod(s) for s in self.shapes.values())
        self.target_fraction=target_fraction
        # Exhaust the shape-induced plateaus, without train/validation/U data.
        sizes={self.dim,self.head_dim,*self.hidden}
        rates={k/n for n in sizes for k in range(1,n+1)}
        target=self.candidate_count*target_fraction
        self.rate=min(rates,key=lambda r:(abs(self.count_for_rate(r)-target),r))
        self.active_count=self.count_for_rate(self.rate)

    @staticmethod
    def number(size,rate):return max(1,min(size,math.floor(size*rate+1e-10)))

    def counts(self,rate=None):
        rate=self.rate if rate is None else rate
        r=self.number(self.dim,rate);d=self.number(self.head_dim,rate)
        q,k=d*self.heads,d*self.kv_heads
        result={}
        for i,size in enumerate(self.hidden):
            h=self.number(size,rate)
            values=(q*r,k*r,k*r,r*q,h*r,h*r,r*h,r,r)
            result.update({f'{self.prefix}{i}.{name}':n for name,n in zip(BLOCK_NAMES,values)})
        return result

    def count_for_rate(self,rate):
        r=self.number(self.dim,rate);d=self.number(self.head_dim,rate)
        return sum(2*r*d*(self.heads+self.kv_heads)+3*r*self.number(h,rate)+2*r for h in self.hidden)

    def sample(self,generator):
        def draw(size):
            return torch.randperm(size,generator=generator)[:self.number(size,self.rate)].sort().values
        return {'residual':draw(self.dim),'blocks':[
            {'head_channels':draw(self.head_dim),'ffn_hidden':draw(h)} for h in self.hidden]}

    def validate(self,selection):
        if not isinstance(selection,dict) or set(selection)!={'residual','blocks'} or len(selection['blocks'])!=len(self.hidden):
            raise ValueError('Incomplete FedSPU neuron selection')
        pairs=[(selection['residual'],self.dim)]
        for block,h in zip(selection['blocks'],self.hidden):
            if set(block)!={'head_channels','ffn_hidden'}:raise ValueError('Invalid FedSPU block selection')
            pairs.extend(((block['head_channels'],self.head_dim),(block['ffn_hidden'],h)))
        for indices,size in pairs:
            if (not torch.is_tensor(indices) or indices.device.type!='cpu' or indices.dtype!=torch.int64
                    or indices.ndim!=1 or len(indices)!=self.number(size,self.rate)
                    or indices.min()<0 or indices.max()>=size or not torch.equal(indices,indices.unique(sorted=True))):
                raise ValueError('Invalid selected neuron indices')

    def coordinates(self,selection,device='cpu'):
        """Compact Cartesian endpoints, avoiding a dense 7B boolean GPU mask."""
        r=selection['residual'].to(device);result={}
        for i,group in enumerate(selection['blocks']):
            d=group['head_channels'].to(device);h=group['ffn_hidden'].to(device)
            q=(torch.arange(self.heads,device=device)[:,None]*self.head_dim+d).flatten()
            k=(torch.arange(self.kv_heads,device=device)[:,None]*self.head_dim+d).flatten()
            indices=((q,r),(k,r),(k,r),(r,q),(h,r),(h,r),(r,h),(r,),(r,))
            result.update({f'{self.prefix}{i}.{n}':v for n,v in zip(BLOCK_NAMES,indices)})
        return result

    @staticmethod
    def index_tensors(selection):
        return [selection['residual'],*(v for b in selection['blocks'] for v in (b['head_channels'],b['ffn_hidden']))]

    def index_bytes(self,selection):return sum(v.numel()*8 for v in self.index_tensors(selection))

    def digest(self,selection):
        value=hashlib.sha256()
        for v in self.index_tensors(selection):value.update(v.numpy().tobytes())
        return value.hexdigest()

    def contract(self):
        return {'version':self.version,'target_scalar_fraction':self.target_fraction,'neuron_fraction':self.rate,
                'candidate_parameters':self.candidate_count,'active_parameters':self.active_count,
                'projector_parameters':self.always_count,'heads':self.heads,'kv_heads':self.kv_heads,
                'head_dim':self.head_dim,'shapes':self.shapes,'always_names':self.always_names}
