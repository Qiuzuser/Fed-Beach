"""FedSPU with persistent client AdamW and an optional fully shared classifier."""
import math
import torch

from alg.CLIP.unified import UnifiedFederatedCLIP
from network.CLIP.fedspu import CLIPNeuronSelector
from util.clip.fedspu import FedSPUExchange,PackedMaskedAdamW
from util.clip.protocol import seed_for,cpu_snapshot


class UnifiedFedSPUCLIP(UnifiedFederatedCLIP):
    def __init__(self,args,train_sizes,model=None,identity=None):
        super().__init__(args,train_sizes,model,identity)
        self.selector=CLIPNeuronSelector(self.model,args.spu_neuron_fraction)
        if set(self.parameters)!=set(self.selector.shapes):raise ValueError('FedSPU trains visual candidates and the shared classifier')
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
        optimizer=PackedMaskedAdamW(self.parameters,masks,lr_first,self.args.weight_decay,eps=1e-8,
                                    state=self.optimizer_states.get(client))
        if not math.isclose(optimizer.optimizer.param_groups[0]['lr'],lr_first,rel_tol=1e-12):
            raise ValueError('FedSPU optimizer and cumulative scheduler state disagree')
        self.model.train();torch.manual_seed(seed_for(self.args.seed,'local_model',round_idx+1,client))
        totals={};examples=updates=0
        for epoch in range(self.args.local_epochs):
            if hasattr(loader.dataset,'set_epoch'):loader.dataset.set_epoch(round_idx+1,epoch)
            if loader.generator is not None:loader.generator.manual_seed(seed_for(self.args.seed,'shuffle',round_idx+1,epoch,client))
            for images,labels in loader:
                self.model.zero_grad(set_to_none=True)
                images=images.to(self.device,dtype=torch.float32);labels=labels.to(self.device,dtype=torch.long)
                with torch.autocast(device_type=self.device.type,enabled=False):
                    loss,components=self.model.training_objective(images,labels,self.args)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FedSPU loss')
                loss.backward();optimizer.step()
                self.steps[client]+=1;optimizer.set_lr(self.learning_rate(client))
                examples+=len(labels);updates+=1
                for key,value in components.items():totals[key]=totals.get(key,0.)+float(value.detach())*len(labels)
        if examples!=self.train_sizes[client]*self.args.local_epochs:raise ValueError('Incomplete FedSPU local epoch')
        self.model.zero_grad(set_to_none=True)
        self.optimizer_states[client]=optimizer.state_dict()
        saved=self.optimizer_states[client]['state']
        self.last_optimizer_stats[client]={'round':round_idx+1,'updates':updates,'active_state_tensor_bytes':optimizer.state_bytes(),
            'state_tensor_bytes':sum(t.numel()*t.element_size() for state in saved.values() for t in state.values()),
            'moment_steps':sorted({int(state['step']) for state in saved.values()}),'discarded_at_round_end':False}
        del optimizer,masks
        self.exchange.collect(client,self.trainable_state())
        return {**{key:value/examples for key,value in totals.items()},'images':examples,'updates':updates,
                'skipped_singleton_samples':0,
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
                'classifier_parameters':sum(p.numel() for n,p in self.parameters.items() if n.startswith('classifier_head.')),
                'optimizer_lifecycle':'persistent_per_client',
                'optimizer_moment_storage':'FP32_CPU_full_original_coordinates; active_slices_on_training_device',
                'optimizer_step':'persistent_scalar_per_original_tensor',
                'last_optimizer_statistics':cpu_snapshot(self.last_optimizer_stats)}

    def round_record(self):return cpu_snapshot(self.exchange.last_aggregation)

    def contract(self):
        return {**super().contract(),'selector':self.selector.contract(),'optimizer_lifecycle':'persistent_per_client',
                'optimizer_version':'original_coordinate_moments_tensor_step_v1',
                'optimizer_eps':1e-8,'broadcast':'next_round_mask_at_round_end; shared_classifier_in_full'}

    def state_dict(self):
        return {'contract':self.contract(),'exchange':self.exchange.state_dict(),'steps':dict(self.steps),
                'completed_rounds':self.completed_rounds,'optimizer_states':self.optimizer_states,
                'last_optimizer_statistics':self.last_optimizer_stats,'auxiliary':self.model.auxiliary_state_dict()}

    def load_state_dict(self,state):
        if state['contract']!=self.contract():
            raise ValueError('Incompatible FedSPU scope, optimizer or broadcast protocol')
        self.validate_persistent_optimizer_states(state)
        if set(state['steps'])!=set(self.weights):raise ValueError('FedSPU optimizer-step clients differ')
        self.exchange.load_state_dict(state['exchange'])
        self.completed_rounds=int(state['completed_rounds'])
        if self.completed_rounds!=self.exchange.rounds:raise ValueError('Inconsistent FedSPU round count')
        self.steps=dict(state['steps']);self.last_optimizer_stats=cpu_snapshot(state['last_optimizer_statistics'])
        self.optimizer_states=cpu_snapshot(state['optimizer_states'])
        self.shared=self.exchange.server;self.private=self.exchange.clients
        self.model.load_auxiliary_state_dict(state['auxiliary']);self.load(self.shared)
