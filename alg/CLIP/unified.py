"""One physical FP32 CLIP, independent persistent client training states."""
import copy
import math
import struct

import torch
from torch.nn import functional as F

from network.CLIP.unified import build_model
from network.CLIP.unified_lora import pego_penalties
from util.clip.protocol import METHODS, LORA_METHODS, PROMPT_METHODS, PROMPT_WARMUP_METHODS, ADAPTER_METHODS, ADAPTER_WARMUP_METHODS, CONTRASTIVE_ADAPTER_METHODS, PERSISTENT_SELECTIVE_METHODS, seed_for, cpu_snapshot
from util.clip.fedmedclip_codec import pack_fam,unpack_fam
from util.common.generalization_adjustment import adjust_ga_weights,ga_step


def build_federated_method(args,train_sizes,model=None,identity=None):
    if args.alg=='spiderclip':
        from alg.CLIP.unified_spider import UnifiedSpiderCLIP
        return UnifiedSpiderCLIP(args,train_sizes,model,identity)
    if args.alg=='fedspu':
        from alg.CLIP.unified_fedspu import UnifiedFedSPUCLIP
        return UnifiedFedSPUCLIP(args,train_sizes,model,identity)
    if args.alg in ('lastkblocks','clipast'):
        from alg.CLIP.unified_selective import UnifiedSelectiveFederation
        return UnifiedSelectiveFederation(args,train_sizes,model,identity)
    return UnifiedFederatedCLIP(args,train_sizes,model,identity)


class UnifiedFederatedCLIP:
    def __init__(self, args, train_sizes, model=None, identity=None):
        if args.alg not in METHODS or not train_sizes or any(n < 1 for n in train_sizes.values()):
            raise ValueError('Expected a supported method and non-empty visible training clients')
        self.args, self.device = args, torch.device(args.device)
        if model is None:
            model, identity = build_model(args)
        self.model = model.to(device=self.device, dtype=torch.float32)
        self.identity = identity
        self.is_prompt = args.alg in PROMPT_METHODS
        self.prompt_warmup = args.alg in PROMPT_WARMUP_METHODS
        self.is_adapter = args.alg in ADAPTER_METHODS
        self.is_lastk = args.alg == 'fedavg_lastk'
        self.lastk_optimizer_statistics = {}
        self.has_classifier = getattr(self.model, 'classifier_head', None) is not None
        if self.has_classifier != bool(getattr(args, 'classifier_head', False)):
            raise ValueError('Classifier-head configuration and model disagree')
        self.adapter_warmup = args.alg in ADAPTER_WARMUP_METHODS
        self.requires_paired_batch = args.alg in CONTRASTIVE_ADAPTER_METHODS
        self.requires_ga_feedback = args.alg=='fedclipga'
        self.has_private = args.alg in ('fedsalora','fedpgp','promptfolio','fedmedclip','pfedmma')
        self.train_sizes = dict(train_sizes)
        self.weights = {c:n/sum(train_sizes.values()) for c,n in train_sizes.items()}
        self.sample_weights = dict(self.weights)
        if args.alg in ('promptfl','fedmedclip','fedclipga'):
            # Preserve method-specific equal weighting / GA initialization.
            self.weights = {c:1/len(train_sizes) for c in train_sizes}
        self.initial_weights=dict(self.weights)
        self.ga_before={};self.ga_pending=False;self.last_ga_feedback={}
        self.wire_upload={};self.wire_download=0
        self.parameters = {n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if not self.parameters:
            raise ValueError('No trainable parameters')
        if args.alg in LORA_METHODS and any('lora_A' not in n and 'lora_B' not in n
                and not (self.has_classifier and n.startswith('classifier_head.')) for n in self.parameters):
            raise ValueError('PEFT scope includes an original CLIP parameter')
        prompt_names = ({'sigma','U','V'} if args.alg == 'fedpgp' else
                        {'ctx_global','ctx_local'} if args.alg == 'promptfolio' else {'ctx'})
        if self.has_classifier:
            prompt_names |= {'classifier_head.weight','classifier_head.bias'}
        if self.is_prompt and set(self.parameters) != prompt_names:
            raise ValueError('Prompt scope must exclude all original backbone parameters')
        allowed=(('shared_adapters.','visual_adapters.','text_adapters.') if args.alg=='pfedmma'
                 else ('fea_attn.','local_mlp.') if args.alg=='fedmedclip' else ('img_adap.',))
        if self.has_classifier:
            allowed += ('classifier_head.',)
        if self.is_adapter and any(not n.startswith(allowed) for n in self.parameters):
            raise ValueError('Adapter scope includes an original backbone parameter')
        if self.is_lastk:
            expected = set(self.model.block_parameter_names)
            if self.has_classifier:
                expected |= {'classifier_head.weight', 'classifier_head.bias'}
            if set(self.parameters) != expected:
                raise ValueError('Last-k scope must contain only selected visual blocks and the shared classifier')
        initial = self.trainable_state()
        self.private_names = ({n for n in initial if 'lora_B' in n} if args.alg == 'fedsalora'
                              else {'U','V'} if args.alg == 'fedpgp'
                              else {'ctx_local'} if args.alg == 'promptfolio'
                              else {n for n in initial if n.startswith(('visual_adapters.','text_adapters.'))} if args.alg=='pfedmma'
                              else {n for n in initial if n.startswith('local_mlp.')} if args.alg=='fedmedclip' else set())
        self.shared = {n:t for n,t in initial.items() if n not in self.private_names}
        self.private = {c:{n:initial[n].clone() for n in self.private_names} for c in train_sizes}
        self.private_buffers={c:cpu_snapshot(self.model.private_buffer_state()) if self.is_adapter else {} for c in train_sizes}
        self.optimizer_states, self.steps = {}, {c:0 for c in train_sizes}
        self.epoch_steps={c:max(1,math.ceil(n/args.batch)-(int(n%args.batch==1) if self.requires_paired_batch else 0)) for c,n in train_sizes.items()}
        self.horizons = {c:args.rounds*args.local_epochs*self.epoch_steps[c] for c in train_sizes}
        self.completed_rounds = 0
        self._aggregate, self._trained = None, set()

    def trainable_state(self):
        return {n:p.detach().cpu().clone() for n,p in self.parameters.items()}

    @torch.no_grad()
    def load(self, values):
        for n,t in values.items():
            self.parameters[n].copy_(t)

    def load_client(self, client):
        self.load(self.shared)
        if self.has_private:
            self.load(self.private[client])
        if self.is_adapter:
            self.model.load_private_buffers(self.private_buffers[client])
        if self.args.alg in ('fedpgp','promptfolio','fedmedclip'):
            self.model.personal = True

    def learning_rate(self, client):
        if self.prompt_warmup or self.adapter_warmup:
            warmup = self.epoch_steps[client]
            if self.steps[client] >= self.horizons[client]:
                return self.args.eta_min
            if self.steps[client] < warmup:
                return self.args.prompt_warmup_lr if self.prompt_warmup else self.args.adapter_warmup_lr
            ratio = (self.steps[client]-warmup)/max(1,self.horizons[client]-warmup)
            return self.args.eta_min + (self.args.lr-self.args.eta_min)*(1+math.cos(math.pi*ratio))/2
        ratio = min(self.steps[client], self.horizons[client])/self.horizons[client]
        return self.args.eta_min + (self.args.lr-self.args.eta_min)*(1+math.cos(math.pi*ratio))/2

    def client_train(self, client, loader, round_idx):
        if self.ga_pending:
            raise RuntimeError('Finish GA feedback before starting another round')
        if round_idx != self.completed_rounds or client in self._trained or client not in self.weights:
            raise ValueError('Train each visible client exactly once per communication round')
        self.load_client(client)
        optimizer = torch.optim.AdamW(list(self.parameters.values()), lr=self.learning_rate(client),
            betas=(.9,.999), eps=1e-8, weight_decay=self.args.weight_decay)
        if client in self.optimizer_states:
            # load_state_dict may alias CPU moment tensors. Copy to keep the
            # committed client state isolated until local training completes.
            optimizer.load_state_dict(cpu_snapshot(self.optimizer_states[client]) if self.is_lastk else self.optimizer_states[client])
        expected_lr = self.learning_rate(client)
        if not math.isclose(optimizer.param_groups[0]['lr'], expected_lr, rel_tol=1e-12):
            raise ValueError('Client optimizer and continuous scheduler state disagree')
        self.model.train()
        torch.manual_seed(seed_for(self.args.seed,'local_model',round_idx+1,client))
        totals = {'total':0.}
        examples, updates, skipped = 0, 0, 0
        for epoch in range(self.args.local_epochs):
            if hasattr(loader.dataset,'set_epoch'):
                loader.dataset.set_epoch(round_idx+1,epoch)
            if loader.generator is not None:
                loader.generator.manual_seed(seed_for(self.args.seed,'shuffle',round_idx+1,epoch,client))
            for images, labels in loader:
                if self.requires_paired_batch and len(labels)<2:
                    skipped+=len(labels)
                    continue
                images = images.to(self.device,dtype=torch.float32,non_blocking=True)
                labels = labels.to(self.device,dtype=torch.long,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type,enabled=False):
                    if self.is_prompt or self.is_adapter or self.has_classifier:
                        loss,components = self.model.training_objective(images,labels,self.args)
                    else:
                        logits = self.model(images)
                        ce = F.cross_entropy(logits,labels,weight=None,reduction='mean',label_smoothing=0.)
                        if self.args.alg == 'fedpego':
                            preserve,diversify = pego_penalties(self.model.lora_entries)
                            regularization = self.args.pego_lambda*(preserve+diversify)
                        else:
                            preserve=diversify=regularization=ce.new_zeros(())
                        loss = ce+regularization
                        components = dict(classification=ce,preserve=preserve,diversify=diversify,
                                          regularization=regularization,total=loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite local loss; round has not been aggregated')
                loss.backward()
                optimizer.step()
                self.steps[client] += 1
                for group in optimizer.param_groups:
                    group['lr'] = self.learning_rate(client)
                for key,value in components.items():
                    totals[key] = totals.get(key,0.)+float(value.detach())*len(labels)
                examples += len(labels)
                updates += 1
        if examples+skipped != self.train_sizes[client]*self.args.local_epochs:
            raise ValueError('Local epoch did not visit every visible training image')
        self.model.zero_grad(set_to_none=True)
        if self.is_lastk:
            self.lastk_optimizer_statistics[client] = {
                'updates': updates, 'discarded_at_phase_end': False,
                'moment_steps': sorted({int(state['step']) for state in optimizer.state.values()}),
                'state_tensor_bytes': sum(v.numel() * v.element_size() for state in optimizer.state.values()
                                          for v in state.values() if torch.is_tensor(v)),
            }
        self.optimizer_states[client] = cpu_snapshot(optimizer.state_dict())
        del optimizer
        update = self.trainable_state()
        if self.is_adapter:
            self.private_buffers[client]=cpu_snapshot(self.model.private_buffer_state())
        if self.has_private:
            self.private[client] = {n:update.pop(n) for n in self.private_names}
        if self.args.alg=='fedmedclip':
            packet=pack_fam(update);self.wire_upload[client]=len(packet)
            update=unpack_fam(packet,update)
        if self._aggregate is None:
            self._aggregate = {n:t*self.aggregation_weight(client,n) for n,t in update.items()}
        else:
            for n,t in update.items():
                self._aggregate[n].add_(t,alpha=self.aggregation_weight(client,n))
        self._trained.add(client)
        stats = {**{k:v/max(examples,1) for k,v in totals.items()}, 'images':examples,'updates':updates,
                'skipped_singleton_samples':skipped,
                'lr_first':expected_lr,'lr_next':self.learning_rate(client),'cumulative_steps':self.steps[client]}
        if self.is_lastk:
            stats.update(active_parameters=sum(p.numel() for p in self.parameters.values()),
                         optimizer=cpu_snapshot(self.lastk_optimizer_statistics[client]))
        return stats

    def parameter_activity(self):
        if not self.is_lastk:
            return None
        count = sum(p.numel() for p in self.parameters.values())
        return {
            'active_parameters': count, 'shared_active_parameters': count, 'private_active_parameters': 0,
            'visual_candidate_parameters': self.model.lastk_summary['visual_candidate_parameters'],
            'visual_active_parameters': self.model.lastk_summary['visual_trainable_parameters'],
            'classifier_parameters': self.model.lastk_summary['classifier_parameters'],
            'selected_blocks_one_based': self.model.lastk_summary['selected_blocks_one_based'],
            'cumulative_global_union': count if any(self.steps.values()) else 0,
            'clients': {c: {'active_parameters': count, 'active_mean': count if steps else 0,
                            'active_max': count if steps else 0, 'union': count if steps else 0}
                        for c, steps in self.steps.items()},
            'probe_passes': 0, 'teacher_parameters': 0, 'teacher_forward_images': 0,
            'optimizer_lifecycle': 'persistent_per_client',
            'last_optimizer_statistics': cpu_snapshot(self.lastk_optimizer_statistics),
        }

    def aggregation_weight(self, client, name):
        # New shared heads use sample-weighted FedAvg. PromptFL's context
        # keeps its method-specific equal-client aggregation.
        return self.sample_weights[client] if name.startswith('classifier_head.') else self.weights[client]

    def aggregate(self):
        if self._trained != set(self.weights):
            raise ValueError('Aggregation requires every visible client')
        if self.requires_ga_feedback and set(self.ga_before)!=set(self.weights):
            raise RuntimeError('GA requires local validation feedback from every source client')
        self.shared,self._aggregate = self._aggregate,None
        if self.args.alg=='fedmedclip':
            packet=pack_fam(self.shared);self.wire_download=len(packet)
            self.shared=unpack_fam(packet,self.shared)
        if self.requires_ga_feedback:self.ga_pending=True
        self._trained.clear()
        self.completed_rounds += 1
        self.load(self.shared)

    def global_model(self):
        self.load(self.shared)
        if self.args.alg == 'fedsalora':
            # Evaluation-only mean: leave the stored private B/Adam states intact.
            mean = {n:torch.stack([self.private[c][n] for c in self.weights]).mean(0)
                    for n in self.private_names}
            self.load(mean)
        elif self.args.alg == 'pfedmma':
            # Benchmark G/U readout only. Persisted private parameters and Adam
            # moments remain local; the next personal load restores them exactly.
            mean = {n:sum(self.private[c][n]*w for c,w in self.weights.items())
                    for n in self.private_names}
            self.load(mean)
        elif self.args.alg in ('fedpgp','promptfolio','fedmedclip'):
            # G/U never read or average private parameters, even at initialization.
            self.model.personal = False
        return self.model

    def personal_model(self, client):
        self.load_client(client)
        return self.model

    def payloads(self, evaluation=False):
        if evaluation:
            # Shared A is already broadcast. G validation also needs the
            # temporary mean B at every source client, without replacing its
            # private B used by P or the next local update.
            sizes = {c:sum(t.numel()*t.element_size() for t in self.private[c].values())
                     if self.args.alg in ('fedsalora','pfedmma') else 0 for c in self.weights}
            return {c:(size,size) for c,size in sizes.items()}
        if self.args.alg=='fedmedclip':
            return {c:(self.wire_upload[c],self.wire_download) for c in self.weights}
        size = sum(t.numel()*t.element_size() for t in self.shared.values())
        return {c:(size,size) for c in self.weights}

    def contract(self):
        result = {'method':self.args.alg,'train_sizes':self.train_sizes,'weights':self.initial_weights,
                'parameter_names':list(self.parameters),'horizons':self.horizons,
                'lr':self.args.lr,'weight_decay':self.args.weight_decay,'eta_min':self.args.eta_min,
                'private_names':sorted(self.private_names),
                'lora_layout':getattr(self.model,'lora_summary',None),
                'mma_layout':getattr(self.model,'mma_summary',None),
                'adapter_layout':getattr(self.model,'adapter_summary',None),
                'prompt_warmup_lr':self.args.prompt_warmup_lr if self.prompt_warmup else None,
                'folio_theta':self.args.folio_theta if self.args.alg=='promptfolio' else None,
                'adapter_warmup_lr':self.args.adapter_warmup_lr if self.adapter_warmup else None,
                'ga_step_size':self.args.ga_step_size if self.requires_ga_feedback else None}
        if self.has_classifier:
            result['classifier_layout'] = self.model.classifier_summary
            result['classifier_aggregation_weights'] = self.sample_weights
            result['dual_head_objective'] = {
                'image_text_CE':1.,'classifier_CE':1.,
                'pego_lambda':self.args.pego_lambda if self.args.alg=='fedpego' else 0.,
                'trip_alpha':self.args.trip_alpha if self.args.alg=='tripclip' else 0.,
                'fedclip_pair_CE':1. if self.args.alg=='fedclip' else 0.,
            }
        if self.is_lastk:
            result.update(lastk_layout=self.model.lastk_summary, optimizer_eps=1e-8,
                          optimizer_lifecycle='persistent_per_client')
        return result

    def validate_persistent_optimizer_states(self, state):
        """Validate dense original-coordinate Adam checkpoints before loading."""
        rounds=state['completed_rounds']
        if not isinstance(rounds,int) or not 0<=rounds<=self.args.rounds or set(state['steps'])!=set(self.weights):
            raise ValueError('Invalid persistent optimizer round or clients')
        expected_clients=set(self.weights) if rounds else set()
        if set(state['optimizer_states'])!=expected_clients:
            raise ValueError('Invalid persistent optimizer lifecycle: missing or unseen clients')
        for client in self.weights:
            steps=state['steps'][client]
            if steps!=rounds*self.epoch_steps[client]*self.args.local_epochs:
                raise ValueError('Persistent optimizer and cumulative scheduler steps disagree')
            if not rounds:continue
            saved=state['optimizer_states'][client]
            if set(saved)!={'state','param_groups'} or len(saved['param_groups'])!=1:
                raise ValueError('Invalid persistent optimizer state layout')
            group=saved['param_groups'][0]
            ids=list(range(len(self.parameters)))
            lr=self.args.eta_min+(self.args.lr-self.args.eta_min)*(1+math.cos(math.pi*min(steps,self.horizons[client])/self.horizons[client]))/2
            if (group['params']!=ids or set(saved['state'])!=set(ids) or tuple(group['betas'])!=(.9,.999)
                    or group['eps']!=1e-8 or group['weight_decay']!=self.args.weight_decay
                    or not math.isclose(group['lr'],lr,rel_tol=1e-12,abs_tol=0.)
                    or group.get('amsgrad',False) or group.get('maximize',False)):
                raise ValueError('Persistent AdamW configuration differs')
            for index,p in zip(ids,self.parameters.values()):
                moments=saved['state'][index]
                if set(moments)!={'step','exp_avg','exp_avg_sq'}:
                    raise ValueError('Invalid persistent AdamW moments')
                step=moments['step']
                if not torch.is_tensor(step) or step.numel()!=1 or float(step)!=steps:
                    raise ValueError('Persistent AdamW step differs from cumulative client updates')
                for key in ('exp_avg','exp_avg_sq'):
                    value=moments[key]
                    if not torch.is_tensor(value) or value.shape!=p.shape or value.dtype!=torch.float32:
                        raise ValueError('Invalid persistent AdamW moment shape or precision')

    def observe_ga_before(self,client,score):
        if not self.requires_ga_feedback or client not in self._trained or client in self.ga_before or not math.isfinite(score):
            raise ValueError('Invalid local GA validation feedback')
        self.ga_before[client]=float(score)

    def finish_ga(self,round_idx,after):
        if not self.ga_pending or round_idx+1!=self.completed_rounds:
            raise RuntimeError('GA adjustment requires this round aggregation')
        step=ga_step(self.args.ga_step_size,round_idx,self.args.rounds)
        updated=adjust_ga_weights(self.weights,self.ga_before,after,step)
        self.last_ga_feedback={'weights_used':dict(self.weights),'before_val_bacc':dict(self.ga_before),
            'after_val_bacc':dict(after),'gaps_after_minus_before':{c:after[c]-self.ga_before[c] for c in self.weights},
            'step_size':step,'step_per_client':step/len(self.weights),'weights_next':updated,
            'validation_evaluations':2*len(self.weights)}
        self.weights=updated;self.ga_before={};self.ga_pending=False
        return cpu_snapshot(self.last_ga_feedback)

    def ga_feedback_packets(self):
        """Two lossless float64 validation scalars per source, before/after.

        A dedicated client channel identifies the sender; common transport
        headers are excluded as they are for the model-parameter payloads.
        """
        if not self.requires_ga_feedback or self.ga_pending or not self.last_ga_feedback:
            raise RuntimeError('GA feedback packets require a completed GA round')
        return {c:struct.pack('<dd',self.last_ga_feedback['before_val_bacc'][c],
                             self.last_ga_feedback['after_val_bacc'][c]) for c in self.weights}

    def state_dict(self):
        if self._trained or self.ga_pending or self.ga_before:
            raise RuntimeError('Checkpoint requires a completed communication round')
        state = {'contract':self.contract(),'shared':self.shared,'private':self.private,
                'optimizer_states':self.optimizer_states,'steps':dict(self.steps),
                'completed_rounds':self.completed_rounds,
                'auxiliary':self.model.auxiliary_state_dict() if self.is_prompt or self.is_adapter or self.is_lastk else {},
                'private_buffers':self.private_buffers,'aggregation_weights':dict(self.weights),
                'ga_feedback':self.last_ga_feedback,'wire_upload':dict(self.wire_upload),'wire_download':self.wire_download}
        if self.is_lastk:
            state['lastk_optimizer_statistics'] = cpu_snapshot(self.lastk_optimizer_statistics)
        return state

    def load_state_dict(self, state):
        if state.get('contract') != self.contract() or set(state['shared']) != set(self.shared):
            raise ValueError('Incompatible client, optimizer, model scope or scheduler checkpoint')
        if set(state['private']) != set(self.private) or not set(state['optimizer_states']).issubset(self.weights):
            raise ValueError('Checkpoint includes missing or unseen-client training state')
        if self.args.alg in PERSISTENT_SELECTIVE_METHODS:
            self.validate_persistent_optimizer_states(state)
        if self.is_lastk:
            for name, value in state['shared'].items():
                if value.shape != self.parameters[name].shape or value.dtype != torch.float32:
                    raise ValueError('Invalid last-k parameter shape or precision')
            self.lastk_optimizer_statistics = cpu_snapshot(state['lastk_optimizer_statistics'])
        self.shared=cpu_snapshot(state['shared']);self.private=cpu_snapshot(state['private'])
        self.optimizer_states=cpu_snapshot(state['optimizer_states'])
        self.steps=dict(state['steps']);self.completed_rounds=int(state['completed_rounds'])
        self.private_buffers=cpu_snapshot(state['private_buffers'])
        if set(self.private_buffers)!=set(self.weights):raise ValueError('Private buffer clients changed')
        saved_weights=state['aggregation_weights']
        if set(saved_weights)!=set(self.weights) or any(not math.isfinite(w) or w<0 for w in saved_weights.values()) or not math.isclose(sum(saved_weights.values()),1.):
            raise ValueError('Invalid saved aggregation weights')
        if not self.requires_ga_feedback and saved_weights!=self.initial_weights:raise ValueError('Static aggregation weights changed')
        self.weights=dict(saved_weights);self.ga_before={};self.ga_pending=False
        self.last_ga_feedback=cpu_snapshot(state['ga_feedback'])
        self.wire_upload=dict(state['wire_upload']);self.wire_download=int(state['wire_download'])
        if self.is_prompt or self.is_adapter or self.is_lastk:
            self.model.load_auxiliary_state_dict(state['auxiliary'])
        self._aggregate=None;self._trained.clear();self.load(self.shared)
