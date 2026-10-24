"""Frozen dual CLIP towers, FedCLIP FAM and complete personalized FedMedCLIP."""
import torch
from torch import nn
from torch.nn import functional as F

from network.CLIP.fedmedclip_mlp import MaskedLinear,FeatureInstanceNorm,LocalMLP
from util.clip.protocol import CLASS_NAMES,TEMPLATE,seed_for,cpu_snapshot


def contrastive_loss(logits, labels):
    if len(labels)<2:
        raise ValueError('FedCLIP batch contrast requires at least two pairs')
    pairs=logits[:,labels]
    target=torch.arange(len(labels),device=labels.device)
    return (F.cross_entropy(pairs,target)+F.cross_entropy(pairs.T,target))/2


def class_kl(source,target,temperature=2.):
    return F.kl_div(F.log_softmax(source/temperature,dim=0),
                    F.softmax(target/temperature,dim=0),reduction='sum')/source.shape[1]


def fused_probabilities(similarities, local_logits):
    fam=F.softmax(100.*similarities,dim=-1)
    local=F.softmax(local_logits,dim=-1)
    fam_entropy=-(fam*fam.clamp_min(1e-8).log()).sum(-1,keepdim=True)
    local_entropy=-(local*local.clamp_min(1e-8).log()).sum(-1,keepdim=True)
    alpha=(fam_entropy+1e-8)/(fam_entropy+local_entropy+2e-8)
    return (1-alpha)*fam+alpha*local


class UnifiedAdapterCLIP(nn.Module):
    def __init__(self,backbone,tokenizer,args):
        super().__init__()
        self.backbone=backbone.float().requires_grad_(False).eval()
        self.method=args.alg
        self.reference_params=sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale=float(backbone.logit_scale.detach())
        self.personal=True
        self.register_buffer('class_tokens',tokenizer([TEMPLATE.format(class_name=c) for c in CLASS_NAMES]))
        with torch.no_grad():
            text=backbone.encode_text(self.class_tokens,normalize=True).detach()
        self.register_buffer('text_features',text)
        width=text.shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_for(args.seed,'clip_output_adapter'))
            if args.alg=='fedmedclip':
                self.fea_attn=nn.Sequential(MaskedLinear(width,width),FeatureInstanceNorm(),nn.ReLU(),
                                            MaskedLinear(width,width),nn.Softmax(dim=-1))
                torch.manual_seed(seed_for(args.seed,'fedmedclip_private_classifier'))
                self.local_mlp=LocalMLP(width,width,8)
            elif args.alg in ('fedclip','fedclipga'):
                self.img_adap=nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,width),nn.Softmax(dim=-1))
            else:
                raise ValueError('Unsupported CLIP Adapter method')
        self.train(False)

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self,images):
        if images.dtype!=torch.float32:
            raise ValueError('Unified Adapter CLIP expects FP32 input')
        with torch.no_grad():
            image=self.backbone.encode_image(images,normalize=False)
        module=self.fea_attn if self.method=='fedmedclip' else self.img_adap
        return F.normalize(image*module(image),dim=-1)

    def forward(self,images):
        features=self.features(images)
        similarities=features@self.text_features.T
        if self.method=='fedmedclip' and self.personal:
            return fused_probabilities(similarities,self.local_mlp(features)).clamp_min(1e-8).log()
        return self.backbone.logit_scale.exp()*similarities

    def training_objective(self,images,labels,args):
        features=self.features(images)
        similarities=features@self.text_features.T
        contrast=contrastive_loss(self.backbone.logit_scale.exp()*similarities,labels)
        private_ce=mutual=contrast.new_zeros(())
        if self.method=='fedmedclip':
            logits=self.local_mlp(features)
            private_ce=F.cross_entropy(logits,labels,weight=None,label_smoothing=0.,reduction='mean')
            mutual=(class_kl(similarities,logits)+class_kl(logits,similarities))/2
        total=contrast+private_ce+.04*mutual
        return total,{'contrastive':contrast,'private_classification':private_ce,'mutual_kl':mutual,'total':total}

    def auxiliary_state_dict(self):
        return cpu_snapshot({'text_features':self.text_features})

    @torch.no_grad()
    def load_auxiliary_state_dict(self,state):
        if set(state)!={'text_features'} or state['text_features'].shape!=self.text_features.shape:
            raise ValueError('Invalid frozen Adapter text-feature state')
        self.text_features.copy_(state['text_features'])

    def private_buffer_state(self):
        return cpu_snapshot(dict(self.local_mlp.named_buffers())) if self.method=='fedmedclip' else {}

    @torch.no_grad()
    def load_private_buffers(self,state):
        buffers=dict(self.local_mlp.named_buffers()) if self.method=='fedmedclip' else {}
        if set(state)!=set(buffers) or any(state[k].shape!=v.shape or state[k].dtype!=v.dtype for k,v in buffers.items()):
            raise ValueError('Invalid private FedMedCLIP BatchNorm state')
        for key,value in state.items():buffers[key].copy_(value)
