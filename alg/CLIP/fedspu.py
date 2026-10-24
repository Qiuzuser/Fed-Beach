"""FedSPU adapter for the historical BiomedCLIP multi-dataset entry.

The current dual-backbone ISIC entry uses UnifiedFedSPUCLIP. Both share the
same selector, strict active-coordinate optimizer and partial exchange.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from util.clip.model_selection import modelsel
from util.clip.fedspu import PackedMaskedAdamW,FedSPUExchange
from network.CLIP.fedspu import CLIPNeuronSelector
from util.clip.protocol import cpu_snapshot,seed_for


class fedspu(nn.Module):
    def __init__(self,args):
        super().__init__();self.args=args
        self.server_model,self.client_model,self.client_weight=modelsel(args,args.device)
        self.visible=[c for c in range(args.n_clients) if c!=getattr(args,'unseen_client',-1)]
        self.selector=CLIPNeuronSelector(self.server_model,args.spu_neuron_fraction)
        self.sample_counts=[0]*args.n_clients;self.steps={c:0 for c in self.visible};self.horizons={}
        self.completed_rounds=0;self.exchange=None;self.trained={};self.active_optimizers={}
        self.optimizer_stats={};self.optimizers=[None]*args.n_clients;self.loss_fun=nn.CrossEntropyLoss()
        self.optimizer_recipe={'name':'AdamW','lr':args.lr,'betas':[.9,.999],'eps':1e-4,
            'weight_decay':args.weight_decay,'lifecycle':'per_round_reset','scheduler':'continuous_client_step_cosine'}
        self.server_model.float()
        for model in self.client_model:model.float()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

    def parameters_for(self,model):
        return {n:p for n,p in model.named_parameters() if n in self.selector.shapes}

    @torch.no_grad()
    def load_values(self,model,values):
        for name,p in self.parameters_for(model).items():p.copy_(values[name])

    def attach_train_loaders(self,loaders):
        if self.exchange is not None:raise RuntimeError('FedSPU loaders already attached')
        for c in self.visible:
            self.sample_counts[c]=len(loaders[c].dataset)
            if self.sample_counts[c]<1:raise ValueError('Empty FedSPU source client')
            self.horizons[c]=self.args.iters*self.args.wk_iters*len(loaders[c])
        total=sum(self.sample_counts);self.client_weight=[n/total for n in self.sample_counts]
        initial={n:p.detach().cpu().clone() for n,p in self.parameters_for(self.server_model).items()}
        self.exchange=FedSPUExchange(initial,self.selector,{c:self.client_weight[c] for c in self.visible},self.args.seed)

    def learning_rate(self,c):return self.args.lr*(1+math.cos(math.pi*min(self.steps[c],self.horizons[c])/self.horizons[c]))/2

    def client_train(self,c_idx,dataloader,round):
        if self.exchange is None or c_idx not in self.visible or round!=self.completed_rounds:
            raise ValueError('Attach source loaders and train the current FedSPU round')
        done=self.trained.get(c_idx,0)
        if done>=self.args.wk_iters:raise RuntimeError('FedSPU local epoch budget exceeded')
        model=self.client_model[c_idx]
        if done==0:
            self.load_values(model,self.exchange.clients[c_idx])
            masks=self.selector.masks(self.exchange.masks[c_idx],self.args.device)
            self.active_optimizers[c_idx]=PackedMaskedAdamW(self.parameters_for(model),masks,self.learning_rate(c_idx),self.args.weight_decay)
        optimizer=self.active_optimizers[c_idx];model.train()
        torch.manual_seed(seed_for(self.args.seed,'local_model',round+1,c_idx,done))
        loss_sum=0.;correct=samples=updates=0
        for images,labels in dataloader:
            model.zero_grad(set_to_none=True)
            images=images.to(self.args.device,dtype=torch.float32);labels=labels.to(self.args.device,dtype=torch.long)
            with torch.autocast(device_type=torch.device(self.args.device).type,enabled=False):
                logits=model(images);loss=F.cross_entropy(logits,labels)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FedSPU loss')
            loss.backward();optimizer.step();self.steps[c_idx]+=1;optimizer.set_lr(self.learning_rate(c_idx))
            loss_sum+=float(loss.detach())*len(labels);correct+=int((logits.argmax(1)==labels).sum())
            samples+=len(labels);updates+=1
        model.zero_grad(set_to_none=True);self.trained[c_idx]=done+1
        self.optimizer_stats[c_idx]={'round':round+1,'state_tensor_bytes':optimizer.state_bytes(),'discarded_at_round_end':True}
        if self.trained[c_idx]==self.args.wk_iters:del self.active_optimizers[c_idx]
        return loss_sum/samples,correct/samples,{'trained_samples':samples,'updates':updates,'active_parameters':self.selector.active_count,
            'cumulative_steps':self.steps[c_idx],'lr_next':self.learning_rate(c_idx),'neuron_fraction':self.selector.rate}

    @torch.no_grad()
    def server_aggre(self):
        if self.active_optimizers or any(self.trained.get(c)!=self.args.wk_iters for c in self.visible):
            raise RuntimeError('Complete every FedSPU client local epoch before aggregation')
        for c in self.visible:
            self.exchange.collect(c,{n:p.detach().cpu().clone() for n,p in self.parameters_for(self.client_model[c]).items()})
        self.exchange.aggregate();self.completed_rounds=self.exchange.rounds;self.trained={}
        self.load_values(self.server_model,self.exchange.server)
        for c in self.visible:self.load_values(self.client_model[c],self.exchange.clients[c])

    @torch.no_grad()
    def evaluate(self,model,loader):
        model.eval();pred=[];truth=[];total=0.;samples=0
        for images,labels in loader:
            images=images.to(self.args.device,dtype=torch.float32);labels=labels.to(self.args.device)
            with torch.autocast(device_type=torch.device(self.args.device).type,enabled=False):logits=model(images)
            total+=float(F.cross_entropy(logits,labels,reduction='sum'));samples+=len(labels)
            pred.append(logits.argmax(-1).cpu());truth.append(labels.cpu())
        p,y=torch.cat(pred),torch.cat(truth)
        return total/samples,float(torch.stack([(p[y==c]==c).float().mean() for c in y.unique()]).mean())

    def client_eval(self,c_idx,loader):return self.evaluate(self.client_model[c_idx],loader)
    def server_eval(self,loader):return self.evaluate(self.server_model,loader)
    def clip_efficiency_active_parameters(self,c_idx):return self.selector.active_count
    def clip_efficiency_payload(self,c_idx):return self.exchange.payloads()[c_idx]
    def clip_round_record(self):return {**self.exchange.last_aggregation,'activity':self.exchange.activity()}

    def clip_checkpoint_state_dict(self):
        if self.active_optimizers or self.trained:raise RuntimeError('FedSPU checkpoint requires completed round')
        return {'version':1,'selector':self.selector.contract(),'sample_counts':self.sample_counts,'steps':self.steps,
                'horizons':self.horizons,'completed_rounds':self.completed_rounds,'exchange':self.exchange.state_dict(),
                'optimizer_stats':self.optimizer_stats,'optimizer_lifecycle':'per_round_reset_no_live_moments'}

    def validate_clip_checkpoint_state_dict(self,state):
        if (state.get('version')!=1 or state.get('selector')!=self.selector.contract()
                or state.get('sample_counts')!=self.sample_counts or state.get('horizons')!=self.horizons):
            raise ValueError('FedSPU checkpoint scope, clients or schedule changed')

    def load_clip_checkpoint_state_dict(self,state):
        self.validate_clip_checkpoint_state_dict(state);self.exchange.load_state_dict(state['exchange'])
        self.steps=dict(state['steps']);self.completed_rounds=int(state['completed_rounds'])
        self.optimizer_stats=cpu_snapshot(state['optimizer_stats']);self.trained={};self.active_optimizers={}
        self.load_values(self.server_model,self.exchange.server)
        for c in self.visible:self.load_values(self.client_model[c],self.exchange.clients[c])
