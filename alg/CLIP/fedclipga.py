"""FedCLIP + released GA for the historical multi-dataset entry.

Current dual-backbone ISIC experiments use main_clip.py / unified.py.
"""
import copy
import math
import time
import torch
from torch.nn import functional as F

from alg.CLIP.fedclip import fedclip,fedclip_contrastive_loss
from util.common.generalization_adjustment import adjust_ga_weights,ga_step


class fedclipga(fedclip):
    def __init__(self,args):
        super().__init__(args)
        self.visible=[c for c in range(args.n_clients) if c!=getattr(args,'unseen_client',-1)]
        self.client_weight=[1/len(self.visible) if c in self.visible else 0. for c in range(args.n_clients)]
        self.completed_rounds=0;self.last_feedback={};self.val_loaders=None
        self.server_model.float()
        for model in self.client_model:model.float()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

    def attach_eval_loaders(self,val_loaders,test_loaders):
        self.val_loaders={c:val_loaders[c] for c in self.visible}

    @torch.no_grad()
    def _evaluate(self,model,loader):
        model.eval();predictions=[];targets=[];losses=0.;samples=0
        for images,labels in loader:
            images=images.to(self.args.device,dtype=torch.float32);labels=labels.to(self.args.device)
            with torch.autocast(device_type=torch.device(self.args.device).type,enabled=False):logits=model(images)
            losses+=float(F.cross_entropy(logits,labels,reduction='sum'));samples+=len(labels)
            predictions.append(logits.argmax(1).cpu());targets.append(labels.cpu())
        if not samples:raise ValueError('GA validation cannot be empty')
        pred,y=torch.cat(predictions),torch.cat(targets)
        bacc=torch.stack([(pred[y==c]==c).float().mean() for c in y.unique()]).mean().item()
        return losses/samples,bacc

    def client_train(self,c_idx,dataloader,round):
        if c_idx not in self.visible or round!=self.completed_rounds:raise ValueError('Invalid GA client/round')
        if self.optimizer_rounds[c_idx]!=round:
            self.optimizers[c_idx]=self._new_optimizer(self.client_model[c_idx]);self.optimizer_rounds[c_idx]=round
        model=self.client_model[c_idx].train();optimizer=self.optimizers[c_idx]
        total=correct=count=skipped=0
        for images,labels in dataloader:
            if len(labels)<2:skipped+=len(labels);continue
            images=images.to(self.args.device,dtype=torch.float32);labels=labels.to(self.args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(self.args.device).type,enabled=False):
                logits=model(images);loss=fedclip_contrastive_loss(logits,labels)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FedCLIP+GA loss')
            loss.backward();optimizer.step();total+=float(loss.detach())*len(labels)
            correct+=int((logits.argmax(1)==labels).sum());count+=len(labels)
        return total/max(count,1),correct/max(count,1),{'trained_samples':count,'skipped_singleton_samples':skipped}

    @torch.no_grad()
    def server_aggre(self):
        if self.val_loaders is None or any(self.optimizer_rounds[c]!=self.completed_rounds for c in self.visible):
            raise RuntimeError('GA needs all trained source clients and their validation loaders')
        started=time.perf_counter()
        before={c:self._evaluate(self.client_model[c],self.val_loaders[c])[1] for c in self.visible}
        used={c:self.client_weight[c] for c in self.visible}
        for name,parameter in self.server_model.named_parameters():
            if not parameter.requires_grad:continue
            average=sum(self.client_model[c].state_dict()[name]*used[c] for c in self.visible)
            parameter.copy_(average)
            for c in self.visible:self.client_model[c].state_dict()[name].copy_(average)
        after={c:self._evaluate(self.client_model[c],self.val_loaders[c])[1] for c in self.visible}
        step=ga_step(self.args.ga_step_size,self.completed_rounds,self.args.iters)
        updated=adjust_ga_weights(used,before,after,step)
        self.last_feedback={'round':self.completed_rounds+1,'weights_used':used,'weights_next':updated,
            'before_val_bacc':before,'after_val_bacc':after,'step_size':step,
            'validation_evaluations':2*len(self.visible),'feedback_seconds':time.perf_counter()-started}
        for c in self.visible:self.client_weight[c]=updated[c]
        self.completed_rounds+=1

    def clip_round_record(self):return copy.deepcopy(self.last_feedback)
    def client_eval(self,c_idx,loader):return self._evaluate(self.client_model[c_idx],loader)
    def server_eval(self,loader):return self._evaluate(self.server_model,loader)

    def clip_checkpoint_state_dict(self):
        return {**super().clip_checkpoint_state_dict(),'version':2,'visible':self.visible,
                'completed_rounds':self.completed_rounds,'weights':self.client_weight,
                'ga_step_size':self.args.ga_step_size,'rounds':self.args.iters,'feedback':self.last_feedback}

    def validate_clip_checkpoint_state_dict(self,state):
        if (state.get('version')!=2 or state.get('visible')!=self.visible
                or state.get('ga_step_size')!=self.args.ga_step_size or state.get('rounds')!=self.args.iters):
            raise ValueError('GA checkpoint configuration changed')
        weights=state['weights']
        if (len(weights)!=len(self.client_weight) or any(not math.isfinite(w) or w<0 for w in weights)
                or not math.isclose(sum(weights),1.) or any(weights[c]!=0 for c in range(len(weights)) if c not in self.visible)):
            raise ValueError('Invalid saved GA weights')
        super().validate_clip_checkpoint_state_dict({'version':1,'optimizer_rounds':state['optimizer_rounds']})

    def load_clip_checkpoint_state_dict(self,state):
        self.validate_clip_checkpoint_state_dict(state)
        self.client_weight=list(state['weights']);self.completed_rounds=int(state['completed_rounds'])
        self.optimizer_rounds=list(state['optimizer_rounds']);self.last_feedback=copy.deepcopy(state['feedback'])
