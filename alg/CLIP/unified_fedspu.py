"""Personalized FedSPU on dual CLIP backbones under the current ISIC protocol."""
import torch
from torch.nn import functional as F

from alg.CLIP.unified import UnifiedFederatedCLIP
from network.CLIP.fedspu import CLIPNeuronSelector
from util.clip.fedspu import FedSPUExchange,PackedMaskedAdamW
from util.clip.protocol import seed_for,cpu_snapshot


class UnifiedFedSPUCLIP(UnifiedFederatedCLIP):
    def __init__(self,args,train_sizes,model=None,identity=None):
        super().__init__(args,train_sizes,model,identity)
        self.selector=CLIPNeuronSelector(self.model,args.spu_neuron_fraction)
        if set(self.parameters)!=set(self.selector.shapes):raise ValueError('FedSPU trains only original vision blocks')
        self.exchange=FedSPUExchange(self.shared,self.selector,self.weights,args.seed)
        self.has_private=True
        self.shared=self.exchange.server;self.private=self.exchange.clients
        self.last_optimizer_stats={}

    def load_client(self,client):self.load(self.exchange.clients[client])

    def client_train(self,client,loader,round_idx):
        if round_idx!=self.completed_rounds or client in self.exchange.trained or client not in self.weights:
            raise ValueError('FedSPU trains each source client once per round')
        self.load_client(client)
        masks=self.selector.masks(self.exchange.masks[client],self.device)
        lr_first=self.learning_rate(client)
        optimizer=PackedMaskedAdamW(self.parameters,masks,lr_first,self.args.weight_decay)
        self.model.train();torch.manual_seed(seed_for(self.args.seed,'local_model',round_idx+1,client))
        total=0.;examples=updates=0
        for epoch in range(self.args.local_epochs):
            if hasattr(loader.dataset,'set_epoch'):loader.dataset.set_epoch(round_idx+1,epoch)
            if loader.generator is not None:loader.generator.manual_seed(seed_for(self.args.seed,'shuffle',round_idx+1,epoch,client))
            for images,labels in loader:
                self.model.zero_grad(set_to_none=True)
                images=images.to(self.device,dtype=torch.float32);labels=labels.to(self.device,dtype=torch.long)
                with torch.autocast(device_type=self.device.type,enabled=False):
                    loss=F.cross_entropy(self.model(images),labels,weight=None,label_smoothing=0.,reduction='mean')
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FedSPU loss')
                loss.backward();optimizer.step()
                self.steps[client]+=1;optimizer.set_lr(self.learning_rate(client))
                examples+=len(labels);updates+=1;total+=float(loss.detach())*len(labels)
        if examples!=self.train_sizes[client]*self.args.local_epochs:raise ValueError('Incomplete FedSPU local epoch')
        self.model.zero_grad(set_to_none=True)
        self.last_optimizer_stats[client]={'round':round_idx+1,'updates':updates,'state_tensor_bytes':optimizer.state_bytes(),
                                           'discarded_at_round_end':True}
        del optimizer,masks
        self.exchange.collect(client,self.trainable_state())
        return {'classification':total/examples,'total':total/examples,'images':examples,'updates':updates,
                'lr_first':lr_first,'lr_next':self.learning_rate(client),'cumulative_steps':self.steps[client],
                'active_parameters':self.selector.active_count,'candidate_parameters':self.selector.candidate_count,
                'neuron_fraction':self.selector.rate,'training_mask_sha256':self.selector.digest(self.exchange.masks[client])}

    def aggregate(self):
        self.exchange.aggregate();self.completed_rounds=self.exchange.rounds
        self.shared=self.exchange.server;self.private=self.exchange.clients
        self.load(self.shared)

    def global_model(self):self.load(self.shared);return self.model
    def personal_model(self,client):self.load_client(client);return self.model
    def payloads(self,evaluation=False):
        if evaluation:
            # P already contains the server values at the next training mask.
            # Reconstruct a temporary G model by downloading its complement;
            # the client keeps its private history and the mask is already known.
            size=4*(self.selector.candidate_count-self.selector.active_count)
            return {c:(0,size) for c in self.weights}
        return self.exchange.payloads()

    def parameter_activity(self):
        return {**self.exchange.activity(),'optimizer':'AdamW_on_packed_active_coordinates',
                'optimizer_lifecycle':'recreated_each_client_round',
                'last_optimizer_statistics':cpu_snapshot(self.last_optimizer_stats)}

    def round_record(self):return cpu_snapshot(self.exchange.last_aggregation)

    def contract(self):
        return {**super().contract(),'selector':self.selector.contract(),'optimizer_lifecycle':'per_round_reset',
                'optimizer_eps':1e-4,'broadcast':'next_round_mask_at_round_end'}

    def state_dict(self):
        return {'contract':self.contract(),'exchange':self.exchange.state_dict(),'steps':dict(self.steps),
                'completed_rounds':self.completed_rounds,'optimizer_states':{},
                'last_optimizer_statistics':self.last_optimizer_stats,'auxiliary':self.model.auxiliary_state_dict()}

    def load_state_dict(self,state):
        if state['contract']!=self.contract() or state['optimizer_states']:
            raise ValueError('Incompatible FedSPU scope, optimizer or broadcast protocol')
        if set(state['steps'])!=set(self.weights):raise ValueError('FedSPU optimizer-step clients differ')
        self.exchange.load_state_dict(state['exchange'])
        self.completed_rounds=int(state['completed_rounds'])
        if self.completed_rounds!=self.exchange.rounds:raise ValueError('Inconsistent FedSPU round count')
        self.steps=dict(state['steps']);self.last_optimizer_stats=cpu_snapshot(state['last_optimizer_statistics'])
        self.shared=self.exchange.server;self.private=self.exchange.clients
        self.model.load_auxiliary_state_dict(state['auxiliary']);self.load(self.shared)
