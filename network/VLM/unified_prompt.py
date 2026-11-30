"""PromptFL/FedPHA/f-KgCoOp/TRIP inputs, with explicit legacy FedPGP support."""
from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from network.VLM.unified import UnifiedLLaVA, OverlengthError, validate_projector
from network.VLM.fedpha import projected_local_prompt, alignment_sums
from network.VLM.kgcoop import knowledge_loss_sum
from network.VLM.trip import reference_cross_entropy_sum
from util.vlm.prompt_protocol import TOKENS
from util.vlm.protocol import seed_for, cpu_copy


def normal(shape, seed):
    value = torch.empty(shape, dtype=torch.float32)
    nn.init.normal_(value, std=.02, generator=torch.Generator().manual_seed(seed))
    return value


class PromptBank(nn.Module):
    def __init__(self, args, hidden_size, vision_size):
        super().__init__()
        self.method = args.alg
        shared = normal((TOKENS, hidden_size), seed_for(args.seed, 'prompt_shared'))
        if self.method == 'promptfl_vlm':
            self.context = nn.Parameter(shared)
        elif self.method == 'fkgcoop_vlm':
            self.ctx = nn.Parameter(shared)
        elif self.method == 'fedpha_vlm':
            self.ctx_global = nn.Parameter(shared)
            self.ctx_local = nn.Parameter(normal((TOKENS, hidden_size), seed_for(args.seed, 'fedpha_local')))
        elif self.method == 'fedpgp_vlm':
            self.sigma = nn.Parameter(shared)
            self.U = nn.Parameter(normal((TOKENS, args.fedpgp_rank), seed_for(args.seed, 'prompt_U')))
            self.V = nn.Parameter(normal((args.fedpgp_rank, hidden_size), seed_for(args.seed, 'prompt_V')))
        elif self.method == 'trip_vlm':
            if args.trip_experts > vision_size:raise ValueError('TRIP keys require experts <= vision feature dimension')
            # Every expert has 16 tokens; mixing experts preserves length 16.
            self.experts = nn.Parameter(normal((args.trip_experts, TOKENS, hidden_size), seed_for(args.seed, 'prompt_experts')))
            keys = torch.empty(args.trip_experts, vision_size, dtype=torch.float32)
            nn.init.orthogonal_(keys, generator=torch.Generator().manual_seed(seed_for(args.seed, 'prompt_router')))
            self.register_buffer('route_keys', keys)
            self.capacity_train, self.capacity_infer = args.trip_capacity_train, args.trip_capacity_infer
            self.seed, self.cluster_iters = args.seed, args.trip_cluster_iters
            self.cache_size, self.route_cache = args.trip_cache_size, OrderedDict()
        else:
            raise ValueError(f'Unknown prompt method: {self.method}')

    def prompt(self, personal=True, weights=None):
        if self.method == 'promptfl_vlm':return self.context
        if self.method == 'fkgcoop_vlm':return self.ctx
        if self.method == 'fedpha_vlm':return self.ctx_local if personal else self.ctx_global
        if self.method == 'fedpgp_vlm':
            # Low-rank composition is a small sensitive reduction, always FP32.
            with torch.autocast(device_type=self.sigma.device.type, enabled=False):
                return self.sigma + self.U @ self.V if personal else self.sigma
        if weights is None:raise ValueError('TRIP requires prefill routing weights')
        with torch.autocast(device_type=self.experts.device.type, enabled=False):
            return torch.einsum('bm,mld->bld', weights.float(), self.experts)

    @torch.no_grad()
    def route(self, token_sequences, training):
        from network.common.trip_routing import cluster_tokens, match_experts
        keys = self.route_keys.detach().float().cpu()
        key_hash = hashlib.sha256(keys.numpy().tobytes()).digest()
        capacity = self.capacity_train if training else self.capacity_infer
        result = []
        for tokens in token_sequences:
            tokens = tokens.detach().float().cpu().contiguous()
            identity = (key_hash, capacity, self.seed, self.cluster_iters,
                        hashlib.sha256(tokens.numpy().tobytes()).digest())
            weights = self.route_cache.get(identity)
            if weights is None:
                with torch.autocast(device_type='cpu',enabled=False):
                    _, centers, counts, _ = cluster_tokens(tokens, len(keys), capacity, self.seed, self.cluster_iters)
                    weights = match_experts(centers, keys, counts)
                if self.cache_size:
                    self.route_cache[identity] = weights
                    if len(self.route_cache) > self.cache_size:self.route_cache.popitem(last=False)
            else:self.route_cache.move_to_end(identity)
            result.append(weights)
        return torch.stack(result).to(device=self.experts.device, dtype=torch.float32)


def insert_prompt(embeds, attention, labels, contexts, cuts, padding_side):
    """Splice valid rows before padding; correct for Med right and NeXT left padding."""
    if padding_side not in ('left', 'right'):raise ValueError('Unknown native padding side')
    if contexts.ndim == 2:contexts = contexts.unsqueeze(0).expand(len(embeds), -1, -1)
    if contexts.shape != (len(embeds), TOKENS, embeds.shape[-1]):
        raise ValueError('Every QA must receive exactly 16 effective prompt tokens')
    contexts = contexts.to(device=embeds.device, dtype=embeds.dtype)
    packed, targets, lengths = [], [], []
    for row, mask, label, context, cut in zip(embeds, attention, labels, contexts, cuts):
        valid = mask.bool(); row, label = row[valid], label[valid]
        if not 0 < cut <= len(row):raise ValueError('Prompt cut must follow a valid image span')
        packed.append(torch.cat((row[:cut], context, row[cut:])))
        targets.append(torch.cat((label[:cut], label.new_full((TOKENS,), -100), label[cut:])))
        lengths.append(len(row)+TOKENS)
    length = max(lengths)
    padded = []
    new_labels = labels.new_full((len(embeds), length), -100)
    new_mask = attention.new_zeros((len(embeds), length))
    positions = labels.new_zeros((len(embeds), length))
    for i, (row, label, size) in enumerate(zip(packed, targets, lengths)):
        missing = length-size
        padding = row.new_zeros((missing, row.shape[-1]))
        padded.append(torch.cat((padding, row)) if padding_side == 'left' else torch.cat((row, padding)))
        start = missing if padding_side == 'left' else 0
        new_labels[i,start:start+size] = label
        new_mask[i,start:start+size] = True
        positions[i,start:start+size] = torch.arange(size, device=embeds.device)
    return torch.stack(padded), new_mask, positions, new_labels


def freeze_scope(model, args):
    if args.prompt_projector!='trainable':raise ValueError('Prompt requires a trainable Projector')
    validate_projector(model)
    reference = sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    model.model.mm_projector.requires_grad_(True)
    for p in model.parameters():p.data = p.data.to(dtype=torch.float32 if p.requires_grad else torch.bfloat16)
    return reference, []


class PromptLLaVA(UnifiedLLaVA):
    def __init__(self, args, native_model=None, tokenizer=None, processor=None):
        # Keep an exact FP32 pretrained projector for the immutable reference.
        reference_projector = []
        def scope(model, method, seed, expected_layers):
            if len(model.model.layers) != expected_layers:raise ValueError('Unexpected Mistral layer count')
            validate_projector(model)
            if method in ('fedpgp_vlm', 'trip_vlm', 'fkgcoop_vlm'):
                reference_projector.append(copy.deepcopy(model.model.mm_projector).requires_grad_(False).eval())
            return freeze_scope(model, args)
        super().__init__(args, native_model, tokenizer, processor, scope_factory=scope)
        self.prompt_bank = PromptBank(args, self.hf_model.config.hidden_size,
                                      self.hf_model.get_vision_tower().config.hidden_size).to(self.device)
        self.reference_projector = reference_projector[0].to(self.device) if reference_projector else None
        self.personal = True
        self.pending_auxiliary = None
        self.last_visual_tokens = None
        self.loss_statistics = {}
        self.layout = [{'kind':'input_prompt','effective_tokens':TOKENS,'hidden_size':self.hf_model.config.hidden_size,
                        'method':args.alg,'projector':args.prompt_projector,
                        'experts':args.trip_experts if args.alg == 'trip_vlm' else None}]
        if args.alg == 'trip_vlm':
            torch.set_num_threads(min(torch.get_num_threads(), args.trip_cpu_threads))
            self.hf_model.get_vision_tower().vision_tower.register_forward_hook(self._capture_visual)

    def _capture_visual(self, module, inputs, output):
        # Original TRIP routing uses final CLIP tokens including CLS. LLM still
        # receives the native penultimate patch features through the projector.
        self.last_visual_tokens = output.last_hidden_state.detach()

    def set_personal(self, value):self.personal = bool(value)

    @contextmanager
    def _teacher_projector(self):
        original = self.hf_model.model.mm_projector
        try:
            if self.reference_projector is not None:self.hf_model.model.mm_projector = self.reference_projector
            yield
        finally:self.hf_model.model.mm_projector = original

    def _prepare_base(self, rows, training, reference=False):
        self.last_visual_tokens = None
        if reference:
            with self._teacher_projector(), torch.no_grad():prepared = super().prepare(rows, training)
        else:prepared = super().prepare(rows, training)
        visual = self.last_visual_tokens
        self.last_visual_tokens = None
        return prepared, visual

    def _route_sequences(self, rows, visual):
        if visual is None:raise RuntimeError('Missing frozen CLIP routing features')
        sizes = [1]*len(rows)
        if self.args.backbone == 'llava_next':
            from llava.mm_utils import get_anyres_image_grid_shape
            edge = self.hf_model.get_vision_tower().config.image_size
            sizes = [1+math.prod(get_anyres_image_grid_shape(row['pil_image'].size,
                     self.hf_model.config.image_grid_pinpoints, edge)) for row in rows]
        if sum(sizes) != len(visual):raise ValueError('Native AnyRes views do not match QA routing groups')
        return [group.flatten(0,1) for group in torch.split(visual, sizes)]

    def _with_prompt(self, rows, prepared, personal, weights=None, *, contexts=None, prompt_mode=None):
        embeds, mask, _, labels, metadata = prepared
        if contexts is None:contexts = self.prompt_bank.prompt(personal, weights)
        cuts, updated = [], []
        for i, (row, meta) in enumerate(zip(rows, metadata)):
            ids = self.encode(row, False)[0]
            start = int((ids == -200).nonzero(as_tuple=False).item())
            cut = start+meta['visual_tokens'];cuts.append(cut)
            updated.append({**meta, 'expanded_tokens':meta['expanded_tokens']+TOKENS,
                'prompt_tokens':meta['prompt_tokens']+TOKENS, 'soft_prompt_tokens':TOKENS,
                'soft_prompt_start':cut,'prompt_mode':prompt_mode or (
                    'personal' if personal and self.args.alg in ('fedpgp_vlm','fedpha_vlm') else 'shared')})
            if weights is not None:updated[-1]['prompt_route_weights'] = weights[i].detach().cpu().tolist()
            if updated[-1]['expanded_tokens'] > self.args.max_length or updated[-1]['prompt_tokens']+64 > self.args.max_length:
                raise OverlengthError(f'{row["id"]}: expanded={updated[-1]["expanded_tokens"]}, '
                    f'soft_prompt=16, visual={meta["visual_tokens"]}; limit={self.args.max_length}, reserve=64; no tokens truncated')
        packed = insert_prompt(embeds, mask, labels, contexts, cuts,
                               getattr(self.hf_model.config, 'tokenizer_padding_side', 'right'))
        return (*packed, updated)

    def prepare(self, rows, training):
        base, visual = self._prepare_base(rows, training)
        weights = self.prompt_bank.route(self._route_sequences(rows, visual), training) if self.args.alg == 'trip_vlm' else None
        return self._with_prompt(rows, base, self.personal, weights)

    def reset_loss_statistics(self):
        self.pending_auxiliary = None
        self.loss_statistics = dict(answer_ce_sum=0., answer_tokens=0, contrast_sum=0., contrast_QA=0,
                                    anchor_kl_sum=0., student_decoder_calls=0, teacher_decoder_calls=0)
        if self.args.alg == 'trip_vlm':
            self.loss_statistics.pop('anchor_kl_sum')
            self.loss_statistics['anchor_soft_ce_sum']=0.
        if self.args.alg == 'fedpha_vlm':
            self.loss_statistics.update(global_answer_ce_sum=0., local_answer_ce_sum=0.,
                                        pull_sum=0., push_sum=0., alignment_QA=0, svd_calls=0)
        if self.args.alg == 'fkgcoop_vlm':
            self.loss_statistics.update(knowledge_sum=0., knowledge_QA=0)

    def _decoder(self, prepared, teacher=False):
        embeds, attention, positions, _, _ = prepared
        key = 'teacher_decoder_calls' if teacher else 'student_decoder_calls'
        self.loss_statistics[key] = self.loss_statistics.get(key, 0)+1
        return self.hf_model.model(inputs_embeds=embeds, attention_mask=attention, position_ids=positions,
                                   use_cache=False, return_dict=True).last_hidden_state

    @staticmethod
    def _last_context(hidden, prepared):
        _, mask, _, _, metadata = prepared
        # Use the answer-free prompt length, never the first supervised label.
        indices = [m.bool().nonzero(as_tuple=False)[meta['prompt_tokens']-1,0]
                   for m,meta in zip(mask,metadata)]
        return hidden[torch.arange(len(indices),device=hidden.device),torch.stack(indices)]

    def _context_features(self, prepared, teacher=False):
        embeds, mask, _, labels, metadata = prepared
        contexts = [row[valid.bool()][:meta['prompt_tokens']] for row,valid,meta in zip(embeds,mask,metadata)]
        lengths = torch.tensor([len(x) for x in contexts],device=embeds.device)
        packed = nn.utils.rnn.pad_sequence(contexts,batch_first=True)
        attention = torch.arange(packed.shape[1],device=embeds.device)[None] < lengths[:,None]
        positions = torch.arange(packed.shape[1],device=embeds.device)[None].expand(len(contexts),-1)
        hidden = self._decoder((packed,attention,positions,None,metadata),teacher)
        return hidden[torch.arange(len(contexts),device=embeds.device),lengths-1]

    def _token_losses(self, student, teacher, targets):
        def chunk_loss(s, t, y):
            with self.autocast():
                logits = self.hf_model.lm_head(s)
                with torch.no_grad():reference = self.hf_model.lm_head(t) if teacher is not None else None
            with torch.autocast(device_type=self.device.type,enabled=False):
                ce = F.cross_entropy(logits.float(),y,reduction='sum')
                anchor = ce.new_zeros(())
                if reference is not None:
                    anchor = reference_cross_entropy_sum(logits,reference)
            return torch.stack((ce,anchor))
        values = student.new_zeros(2,dtype=torch.float32)
        chunk_size = self.args.prompt_loss_chunk_tokens
        for start in range(0,len(targets),chunk_size):
            end = start+chunk_size
            t = teacher[start:end] if teacher is not None else student[start:end].detach()
            values = values+checkpoint(chunk_loss,student[start:end],t,targets[start:end],
                                      use_reentrant=False,preserve_rng_state=False)
        return values.unbind()

    def loss_sum(self, rows):
        if self.pending_auxiliary is not None:raise RuntimeError('Previous auxiliary gradient was not consumed')
        if not self.loss_statistics:self.reset_loss_statistics()
        if self.args.alg == 'fedpha_vlm':return self._fedpha_loss_sum(rows)
        with self.autocast():
            base, visual = self._prepare_base(rows, True)
            weights = self.prompt_bank.route(self._route_sequences(rows,visual),True) if self.args.alg == 'trip_vlm' else None
            prompted = self._with_prompt(rows,base,True,weights)
            hidden = self._decoder(prompted)
            labels = prompted[3]
            valid = labels[:,1:].ne(-100) & prompted[1][:,1:].bool()
            targets = labels[:,1:][valid]
            if not len(targets):raise ValueError('Prompt training needs answer/EOS tokens')
            student = hidden[:,:-1][valid]
            teacher = None
            if self.args.alg == 'trip_vlm' and self.args.trip_anchor:
                with torch.no_grad():
                    reference,_ = self._prepare_base(rows,True,reference=True)
                    reference_hidden = self._decoder(reference,teacher=True)
                    reference_valid = reference[3][:,1:].ne(-100) & reference[1][:,1:].bool()
                    reference_targets = reference[3][:,1:][reference_valid]
                    if not torch.equal(targets,reference_targets):raise ValueError('TRIP answer alignment changed')
                    teacher = reference_hidden[:,:-1][reference_valid]
            task,anchor = self._token_losses(student,teacher,targets)
            if self.args.alg == 'fedpgp_vlm' and self.args.fedpgp_mu:
                personal_features = self._last_context(hidden,prompted)
                shared = self._with_prompt(rows,base,False)
                shared_features = self._context_features(shared)
                with torch.no_grad():
                    reference,_ = self._prepare_base(rows,True,reference=True)
                    reference_features = self._context_features(reference,teacher=True)
                with torch.autocast(device_type=self.device.type,enabled=False):
                    positive = F.cosine_similarity(reference_features.detach().float(),shared_features.float(),dim=-1)
                    negative = F.cosine_similarity(shared_features.float(),personal_features.float(),dim=-1)
                    logits = torch.stack((positive,negative),dim=-1)/self.args.fedpgp_temperature
                    contrast = F.cross_entropy(logits,torch.zeros(len(rows),dtype=torch.long,device=self.device),reduction='sum')
                self.pending_auxiliary = (self.args.fedpgp_mu*contrast,len(rows))
                self.loss_statistics['contrast_sum'] += float(contrast.detach())
                self.loss_statistics['contrast_QA'] += len(rows)
            if self.args.alg == 'fkgcoop_vlm':
                knowledge = task.new_zeros(())
                if self.args.kgcoop_weight:
                    # Reuse the causal student's final pre-answer position.
                    # The fixed reference receives only image/question context.
                    prompted_features = self._last_context(hidden,prompted)
                    with torch.no_grad():
                        reference,_ = self._prepare_base(rows,False,reference=True)
                        reference_features = self._context_features(reference,teacher=True)
                    knowledge = knowledge_loss_sum(prompted_features,reference_features)
                    self.pending_auxiliary = (self.args.kgcoop_weight*knowledge,len(rows))
                self.loss_statistics['knowledge_sum'] += float(knowledge.detach())
                self.loss_statistics['knowledge_QA'] += len(rows)
        self.loss_statistics['answer_ce_sum'] += float(task.detach())
        self.loss_statistics['anchor_soft_ce_sum' if self.args.alg=='trip_vlm' else 'anchor_kl_sum'] += float(anchor.detach())
        self.loss_statistics['answer_tokens'] += len(targets)
        total = task+(self.args.trip_anchor*anchor if self.args.alg == 'trip_vlm' else 0.)
        return total,len(targets),prompted[-1]

    def _fedpha_loss_sum(self, rows):
        with self.autocast():
            base, _ = self._prepare_base(rows, True)
            local = self._with_prompt(rows, base, True)
            global_branch = self._with_prompt(rows, base, False)
            local_hidden = self._decoder(local)
            global_hidden = self._decoder(global_branch)
            valid = local[3][:,1:].ne(-100) & local[1][:,1:].bool()
            targets = local[3][:,1:][valid]
            if not len(targets):raise ValueError('FedPHA training needs answer/EOS tokens')
            # Both branches supervise the very same answer/EOS positions. Each
            # CE is divided by N_tokens, not by twice that count.
            local_ce, _ = self._token_losses(local_hidden[:,:-1][valid], None, targets)
            global_ce, _ = self._token_losses(global_hidden[:,:-1][valid], None, targets)
            projected = projected_local_prompt(self.prompt_bank.ctx_global,
                self.prompt_bank.ctx_local, self.args.fedpha_ratio)
            self.loss_statistics['svd_calls'] += 1
            projected_branch = self._with_prompt(rows, base, True, contexts=projected,
                                                  prompt_mode='projected_local')
            # The causal decoder's last answer-free context cannot attend to
            # later answer tokens. The third branch executes only the context.
            local_features = self._last_context(local_hidden, local)
            global_features = self._last_context(global_hidden, global_branch)
            projected_features = self._context_features(projected_branch)
            pull, push = alignment_sums(global_features, local_features, projected_features,
                                         self.args.fedpha_alpha)
            self.pending_auxiliary = (pull + push, len(rows))
        total = local_ce + global_ce
        for key, value in (('local_answer_ce_sum',local_ce),('global_answer_ce_sum',global_ce),
                           ('answer_ce_sum',total),('pull_sum',pull),('push_sum',push)):
            self.loss_statistics[key] += float(value.detach())
        self.loss_statistics['answer_tokens'] += len(targets)
        self.loss_statistics['alignment_QA'] += len(rows)
        return total, len(targets), local[-1]

    def pop_auxiliary(self):
        value,self.pending_auxiliary = self.pending_auxiliary,None
        return value

    def fixed_state(self):
        state = {'route_keys':cpu_copy(self.prompt_bank.route_keys)} if self.args.alg == 'trip_vlm' else {}
        if self.reference_projector is not None:
            state['reference_projector'] = cpu_copy(self.reference_projector.state_dict())
        return state

    def load_fixed_state(self, state):
        expected = self.fixed_state()
        if state.keys() != expected.keys():raise ValueError('Missing Prompt fixed inference state')
        def verify(value, target):
            if isinstance(value,dict):
                if not isinstance(target,dict) or value.keys() != target.keys():raise ValueError('Fixed prompt state structure changed')
                for name in value:verify(value[name],target[name])
            elif (not torch.is_tensor(value) or value.dtype != torch.float32 or value.shape != target.shape
                  or not torch.equal(value.cpu(),target)):
                raise ValueError('Fixed router or pretrained reference changed across a resume')
        verify(state,expected)
        if self.args.alg == 'trip_vlm':self.prompt_bank.route_cache.clear()
