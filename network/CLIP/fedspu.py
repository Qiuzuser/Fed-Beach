"""FedSPU neuron-endpoint selection on native CLIP vision blocks.

Keep the complete forward graph. Residual channels are tied along the vision
stream; each block samples shared Q/K/V channels and its own FFN hidden units.
Only connections with both active endpoints update. No pretrained parameters
are split, pruned, reinitialized or replaced with a PEFT module.
"""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from util.clip.protocol import spec_for,cpu_snapshot
from network.CLIP.unified_classifier import SharedClassifierMixin, dual_classification_loss


class FedSPUCLIP(SharedClassifierMixin, nn.Module):
    def __init__(self,backbone,tokenizer,args):
        super().__init__()
        self.backbone=backbone.float().requires_grad_(False).eval()
        self.backbone_name=args.backbone
        self.method=getattr(args,'alg','fedspu')
        self.reference_params=sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale=float(backbone.logit_scale.detach())
        self.block_kind='timm' if args.backbone=='biomedclip' else 'openai'
        self.candidate_prefix=('backbone.visual.trunk.blocks.' if self.block_kind=='timm'
                               else 'backbone.visual.transformer.resblocks.')
        for block in self.vision_blocks:block.requires_grad_(True)
        spec=spec_for(args)
        self.num_classes=len(spec['classes'])
        self.register_buffer('class_tokens',tokenizer([spec['template'].format(class_name=c) for c in spec['class_names']]))
        with torch.no_grad():text=backbone.encode_text(self.class_tokens,normalize=True).detach()
        self.register_buffer('text_features',text)
        self.init_classifier(getattr(args,'classifier_head',False),args.seed,args.backbone,spec['name'],width=text.shape[-1])
        self.train(False)

    @property
    def vision_blocks(self):
        return (self.backbone.visual.trunk.blocks if self.block_kind=='timm'
                else self.backbone.visual.transformer.resblocks)

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        for block in self.vision_blocks:block.train(mode)
        return self

    def forward(self,images,return_branches=False):
        if images.dtype!=torch.float32:raise ValueError('FedSPU CLIP requires FP32 images')
        # Frozen vision projection must still transmit gradients to the blocks.
        image=self.backbone.encode_image(images,normalize=True)
        logits=self.backbone.logit_scale.exp()*image@self.text_features.T
        return self.classification_output(logits,image,return_branches)

    def training_objective(self,images,labels,args=None):
        if self.classifier_head is not None:
            return dual_classification_loss(*self(images,return_branches=True),labels)
        loss=F.cross_entropy(self(images),labels,weight=None,reduction='mean',label_smoothing=0.)
        return loss,{'classification':loss,'total':loss}

    def auxiliary_state_dict(self):return cpu_snapshot({'text_features':self.text_features})

    @torch.no_grad()
    def load_auxiliary_state_dict(self,state):
        if set(state)!={'text_features'} or state['text_features'].shape!=self.text_features.shape:
            raise ValueError('FedSPU fixed text features changed')
        self.text_features.copy_(state['text_features'])


class CLIPNeuronSelector:
    version='clip_fedspu_neuron_endpoints_v1'

    def __init__(self,model,rate=.5):
        if not math.isfinite(rate) or not 0<rate<=1:raise ValueError('FedSPU neuron fraction must be in (0,1]')
        self.rate=rate;self.prefix=model.candidate_prefix;self.kind=model.block_kind
        self.independent_qkv=getattr(model,'independent_qkv',False)
        blocks=model.vision_blocks
        if not len(blocks):raise ValueError('FedSPU needs visual transformer blocks')
        self.dim=(blocks[0].norm1.weight.numel() if self.kind=='timm' else blocks[0].ln_1.weight.numel())
        self.hidden=[(b.mlp.fc1.out_features if self.kind=='timm' else b.mlp.c_fc.out_features) for b in blocks]
        self.shapes={n:tuple(p.shape) for n,p in model.named_parameters() if n.startswith(self.prefix)}
        self.head_shapes={n:tuple(p.shape) for n,p in model.named_parameters() if n.startswith('classifier_head.')}
        self.shapes.update(self.head_shapes)
        self.candidate_count=sum(math.prod(shape) for shape in self.shapes.values())
        self.active_count=sum(self.counts().values())
        if set(self.shapes)!=set(self.counts()):raise ValueError('Unrecognized CLIP block parameters')

    def number(self,size):return max(1,min(size,math.floor(size*self.rate+1e-10)))

    def names(self):
        if self.independent_qkv:
            root='attn.qkv.' if self.kind=='timm' else 'attn.'
            attributes=('weight','bias') if self.kind=='timm' else ('in_proj_weight','in_proj_bias')
            first=tuple(f'{root}parametrizations.{attribute}.original{i}' for attribute in attributes for i in range(3))
            rest=(('attn.proj.weight','attn.proj.bias','mlp.fc1.weight','mlp.fc1.bias',
                   'mlp.fc2.weight','mlp.fc2.bias','norm1.weight','norm1.bias','norm2.weight','norm2.bias')
                  if self.kind=='timm' else
                  ('attn.out_proj.weight','attn.out_proj.bias','mlp.c_fc.weight','mlp.c_fc.bias',
                   'mlp.c_proj.weight','mlp.c_proj.bias','ln_1.weight','ln_1.bias','ln_2.weight','ln_2.bias'))
            return first+rest
        if self.kind=='timm':
            return ('attn.qkv.weight','attn.qkv.bias','attn.proj.weight','attn.proj.bias',
                    'mlp.fc1.weight','mlp.fc1.bias','mlp.fc2.weight','mlp.fc2.bias',
                    'norm1.weight','norm1.bias','norm2.weight','norm2.bias')
        return ('attn.in_proj_weight','attn.in_proj_bias','attn.out_proj.weight','attn.out_proj.bias',
                'mlp.c_fc.weight','mlp.c_fc.bias','mlp.c_proj.weight','mlp.c_proj.bias',
                'ln_1.weight','ln_1.bias','ln_2.weight','ln_2.bias')

    def counts(self):
        r=a=self.number(self.dim);result={}
        for i,hidden in enumerate(self.hidden):
            h=self.number(hidden)
            values=(3*a*r,3*a,r*a,r,h*r,h,r*h,r,r,r,r,r)
            if self.independent_qkv:values=(a*r,a*r,a*r,a,a,a,*values[2:])
            result.update({f'{self.prefix}{i}.{n}':v for n,v in zip(self.names(),values)})
        result.update({n:math.prod(shape) for n,shape in self.head_shapes.items()})
        return result

    def sample(self,generator):
        def draw(size):
            return (torch.arange(size) if self.rate==1 else
                    torch.randperm(size,generator=generator)[:self.number(size)].sort().values)
        return {'residual':draw(self.dim),'blocks':[{'attention':draw(self.dim),'hidden':draw(h)} for h in self.hidden]}

    def validate(self,selection):
        if set(selection)!={'residual','blocks'} or len(selection['blocks'])!=len(self.hidden):
            raise ValueError('FedSPU mask layout changed')
        pairs=[(selection['residual'],self.dim)]
        for group,h in zip(selection['blocks'],self.hidden):
            if set(group)!={'attention','hidden'}:raise ValueError('Invalid FedSPU neuron group')
            pairs.extend(((group['attention'],self.dim),(group['hidden'],h)))
        for indices,size in pairs:
            if (indices.dtype!=torch.int64 or indices.ndim!=1 or len(indices)!=self.number(size)
                    or indices.min()<0 or indices.max()>=size or not torch.equal(indices,indices.unique(sorted=True))):
                raise ValueError('Invalid FedSPU neuron indices')

    def masks(self,selection,device='cpu'):
        def vector(size,indices):
            mask=torch.zeros(size,dtype=torch.bool,device=device);mask[indices.to(device)]=True;return mask
        r=vector(self.dim,selection['residual']);result={}
        for i,(group,hidden) in enumerate(zip(selection['blocks'],self.hidden)):
            a=vector(self.dim,group['attention']);qkv=a.repeat(3);h=vector(hidden,group['hidden'])
            values=(qkv[:,None]&r[None,:],qkv,r[:,None]&a[None,:],r,
                    h[:,None]&r[None,:],h,r[:,None]&h[None,:],r,r,r,r,r)
            if self.independent_qkv:
                values=(*values[0].chunk(3),*values[1].chunk(3),*values[2:])
            result.update({f'{self.prefix}{i}.{name}':value for name,value in zip(self.names(),values)})
        # The new shared classifier is trained and broadcast in full. The
        # method's stochastic neuron rule applies only to original visual blocks.
        result.update({n:torch.ones(shape,dtype=torch.bool,device=device) for n,shape in self.head_shapes.items()})
        return result

    @staticmethod
    def index_tensors(selection):
        return [selection['residual'],*(t for b in selection['blocks'] for t in (b['attention'],b['hidden']))]

    def index_bytes(self,selection):
        return 0 if self.rate==1 else sum(t.numel()*t.element_size() for t in self.index_tensors(selection))

    def digest(self,selection):
        digest=hashlib.sha256()
        for tensor in self.index_tensors(selection):digest.update(tensor.cpu().numpy().tobytes())
        return digest.hexdigest()

    def contract(self):
        return {'version':self.version,'neuron_fraction':self.rate,'kind':self.kind,'shapes':self.shapes,
                'classifier_policy':'fully_active_shared' if self.head_shapes else None,
                'candidate_parameters':self.candidate_count,'active_parameters':self.active_count}
