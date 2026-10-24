"""Prompt protocol tests: layout, effective length, private state and true loss weighting."""
import copy
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from main_vlm import parse_args, run
from alg.VLM.unified_prompt import FederatedPrompt
from network.VLM.unified_prompt import PromptBank, PromptLLaVA, insert_prompt
from util.vlm.protocol import configure_precision, cpu_copy, schedule_scale
from util.vlm.prompt_protocol import contract


def args_for(directory, method='promptfl_vlm', mode='trainable', **overrides):
    args=parse_args(['--alg',method,'--prompt_projector',mode,'--device','cpu','--output',str(directory),
                    '--smoke_samples','5','--rounds','4','--micro_batch','2','--accumulation','2',
                    '--trip_cluster_iters','3'])
    for key,value in overrides.items():setattr(args,key,value)
    return args


def records(n=5):
    return [dict(id=str(i),image='image.png',question='Is it normal?',answer='yes',answer_type='CLOSED',
                 dataset='toy',features=[.1+i*.1,.2,-.3,.5-i*.1],label=i%2,tokens=[1,17,2,29,3,11][i]) for i in range(n)]


class TinyPrompt(nn.Module):
    def __init__(self,args):
        super().__init__();self.args=args
        self.mm_projector=nn.Linear(4,4).requires_grad_(args.prompt_projector=='trainable')
        self.head=nn.Linear(4,2).requires_grad_(False)
        self.reference_parameters=sum(p.numel() for p in self.parameters())
        self.reference_projector=copy.deepcopy(self.mm_projector).requires_grad_(False) if args.prompt_projector=='trainable' and args.alg!='promptfl_vlm' else None
        self.prompt_bank=PromptBank(args,4,8)
        self.layout=[{'tokens':16,'method':args.alg}];self.personal=True
        self.pending_auxiliary=None;self.reset_loss_statistics()
    @property
    def device(self):return self.prompt_bank.parameters().__next__().device
    def set_personal(self,value):self.personal=value
    def train_mode(self):self.eval()
    reset_loss_statistics=PromptLLaVA.reset_loss_statistics
    pop_auxiliary=PromptLLaVA.pop_auxiliary
    fixed_state=PromptLLaVA.fixed_state
    load_fixed_state=PromptLLaVA.load_fixed_state
    def regularizer_backward(self,*args):return 0.
    def loss_sum(self,rows):
        x=torch.tensor([r['features'] for r in rows]);y=torch.tensor([r['label'] for r in rows])
        weights=torch.full((len(rows),self.args.trip_experts),1./self.args.trip_experts) if self.args.alg=='trip_vlm' else None
        prompt=self.prompt_bank.prompt(True,weights)
        prompt=prompt.mean(dim=-2)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=getattr(self.args,'toy_amp',True)):
            feature=self.mm_projector(x)
            logits=self.head(feature+prompt.to(feature.dtype))
        counts=torch.tensor([r['tokens'] for r in rows],dtype=torch.float32)
        task=(F.cross_entropy(logits.float(),y,reduction='none')*counts).sum()
        count=int(counts.sum())
        if self.args.alg=='fedpgp_vlm':
            # A separate per-QA objective exposes accidental answer-length weighting.
            auxiliary=((self.prompt_bank.sigma.mean(0)[None]-x)**2).sum()
            auxiliary=auxiliary+(self.prompt_bank.U.square().sum()+self.prompt_bank.V.square().sum())*len(rows)
            self.pending_auxiliary=(self.args.fedpgp_mu*auxiliary,len(rows))
            self.loss_statistics['contrast_sum']+=float(auxiliary.detach())
            self.loss_statistics['contrast_QA']+=len(rows)
        self.loss_statistics['answer_ce_sum']+=float(task.detach());self.loss_statistics['answer_tokens']+=count
        return task,count,[{'visual_tokens':576} for _ in rows]
    def generate_one(self,row):
        return dict(raw_output=row['answer'],prompt=row['question'],soft_prompt_tokens=16,
                    prompt_mode='personal' if self.personal else 'shared',generated_token_ids=[3,2],
                    generated_token_count=2,stop_reason='eos',reached_length_limit=False)


def method_for(args,counts):
    configure_precision(args.seed)
    return FederatedPrompt(args,TinyPrompt(args),counts)


def test_aligned_initialization_and_effective_token_budget(tmp_path):
    plain=PromptBank(args_for(tmp_path),4096,1024)
    pgp=PromptBank(args_for(tmp_path,'fedpgp_vlm'),4096,1024)
    trip=PromptBank(args_for(tmp_path,'trip_vlm'),4096,1024)
    assert torch.equal(plain.context,pgp.sigma)
    assert torch.count_nonzero(pgp.U)==pgp.U.numel() and torch.count_nonzero(pgp.V)==pgp.V.numel()
    assert tuple(trip.experts.shape)==(4,16,4096)
    assert sum(p.numel() for p in plain.parameters())==65536
    assert sum(p.numel() for p in pgp.parameters())==81984
    assert sum(p.numel() for p in trip.parameters())==262144
    assert trip.prompt(weights=torch.ones(2,4)/4).shape==(2,16,4096)
    assert all(p.dtype==torch.float32 for p in trip.parameters())
    torch.testing.assert_close(trip.route_keys@trip.route_keys.T,torch.eye(4),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('padding_side',['left','right'])
def test_insertion_preserves_native_valid_sequence_and_gradients(padding_side):
    embeds=torch.arange(2*8*3).reshape(2,8,3).to(torch.bfloat16)
    attention=torch.ones(2,8,dtype=torch.bool)
    attention[1,:3 if padding_side=='left' else 0]=False
    if padding_side=='right':attention[1,5:]=False
    labels=torch.arange(16).reshape(2,8)
    context=nn.Parameter(torch.randn(16,3))
    result=insert_prompt(embeds,attention,labels,context,[4,3],padding_side)
    for i,cut in enumerate([4,3]):
        row=result[0][i,result[1][i].bool()]
        target=result[3][i,result[1][i].bool()]
        old=embeds[i,attention[i]];original_labels=labels[i,attention[i]]
        assert torch.equal(torch.cat((row[:cut],row[cut+16:])),old)
        assert torch.equal(torch.cat((target[:cut],target[cut+16:])),original_labels)
        assert (target[cut:cut+16]==-100).all()
        assert torch.equal(result[2][i,result[1][i].bool()],torch.arange(len(row)))
    result[0].float().sum().backward()
    assert context.grad.dtype==torch.float32 and torch.count_nonzero(context.grad)==context.numel()


def test_router_is_per_qa_and_independent_of_expert_updates(tmp_path):
    bank=PromptBank(args_for(tmp_path,'trip_vlm'),4,8)
    features=[torch.randn(19,8),torch.randn(27,8)]
    together=bank.route(features,False)
    individual=torch.cat([bank.route([x],False) for x in features])
    assert torch.equal(together,individual)
    bank.route_cache.clear()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        mixed=bank.route(features,False)
    assert mixed.dtype==torch.float32 and torch.equal(together,mixed)
    with torch.no_grad():bank.experts.add_(10)
    assert torch.equal(together,bank.route(features,False))
    assert torch.equal(together.flip(0),bank.route(features[::-1],False))
    assert not bank.route_keys.requires_grad and bank.route_keys.dtype==torch.float32


@pytest.mark.parametrize('mode',['trainable'])
@pytest.mark.parametrize('method',['promptfl_vlm','fedpgp_vlm','trip_vlm'])
def test_aggregation_private_state_and_complete_resume(tmp_path,method,mode):
    args=args_for(tmp_path,method,mode,micro_batch=1,accumulation=1)
    engine=method_for(args,{0:2,1:3});snapshots={}
    for cid,n in engine.counts.items():
        engine.train_client(cid,[[r] for r in records(n)],0)
        snapshots[cid]=cpu_copy(engine.params)
    private=cpu_copy(engine.private)
    engine.aggregate()
    for name in engine.shared_names:
        rate=.5 if method=='promptfl_vlm' and name.startswith('prompt_bank.') else .4
        torch.testing.assert_close(engine.global_state[name],snapshots[0][name]*rate+snapshots[1][name]*(1-rate))
    if method=='fedpgp_vlm':
        assert set(engine.private_names)=={'prompt_bank.U','prompt_bank.V'}
        model=engine.global_model(True)
        assert torch.equal(model.prompt_bank.prompt(model.personal),model.prompt_bank.sigma)
        for cid in engine.counts:
            model=engine.personal_model(cid)
            torch.testing.assert_close(model.prompt_bank.prompt(model.personal),model.prompt_bank.sigma+private[cid]['prompt_bank.U']@private[cid]['prompt_bank.V'])
            for name in engine.private_names:assert torch.equal(engine.private[cid][name],private[cid][name])
    payload=sum(v.numel()*4 for v in engine.global_state.values())
    assert engine.communication=={'upload':payload*2,'download':payload*2,'evaluation_upload':0,'evaluation_download':0}
    saved=cpu_copy(engine.state_dict())
    restored=method_for(copy.deepcopy(args),engine.counts);restored.load_state_dict(saved)
    for current in (engine,restored):
        for cid,n in current.counts.items():current.train_client(cid,[[r] for r in records(n)],1)
        current.aggregate()
    for name,value in engine.global_state.items():assert torch.equal(value,restored.global_state[name])
    for cid in engine.counts:
        for name,value in engine.private[cid].items():assert torch.equal(value,restored.private[cid][name])
    assert engine.steps==restored.steps=={0:4,1:6}


@pytest.mark.parametrize('optimizer_device',['cpu','model'])
def test_auxiliary_qa_mean_is_separate_from_answer_token_mean(tmp_path,optimizer_device):
    # Isolate normalization algebra from BF16 rounding changes caused by
    # moving division before versus after the backward GEMMs.
    args=args_for(tmp_path,'fedpgp_vlm','trainable',optimizer_device=optimizer_device,toy_amp=False)
    engine=method_for(args,{0:6})
    reference=copy.deepcopy(engine.model)
    named={n:p for n,p in reference.named_parameters() if p.requires_grad}
    groups=[{'params':[p for n,p in named.items() if ('mm_projector.' in n)==projector],
             'lr':args.projector_lr if projector else args.lr,
             'reference_lr':args.projector_lr if projector else args.lr} for projector in (False,True)]
    optimizer=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    rows=records(6)
    engine.train_client(0,[rows[:2],rows[2:4],rows[4:]],0)
    for step,window in enumerate([rows[:4],rows[4:]]):
        optimizer.zero_grad(set_to_none=True)
        task,tokens,_=reference.loss_sum(window)
        auxiliary,count=reference.pop_auxiliary()
        (task/tokens+auxiliary/count).backward()
        torch.nn.utils.clip_grad_norm_(list(named.values()),1.)
        for group in optimizer.param_groups:group['lr']=group['reference_lr']*schedule_scale(step,8)
        optimizer.step()
    for name,p in engine.params.items():torch.testing.assert_close(p,named[name],atol=2e-7,rtol=2e-5)
    assert all(entry['exp_avg'].dtype==entry['exp_avg_sq'].dtype==torch.float32
               for entry in engine.optimizers[0]['state'].values())


def test_fixed_inference_state_rejects_changed_keys(tmp_path):
    engine=method_for(args_for(tmp_path,'trip_vlm'),{0:2})
    state=engine.model.fixed_state();state['route_keys'][0,0]+=1
    with pytest.raises(ValueError,match='Fixed router'):engine.model.load_fixed_state(state)


def test_prompt_contract_and_queue_cover_both_models_without_lora(tmp_path):
    from util.vlm.queue import parse_prompt_queue as parse_queue
    from util.vlm.queue import jobs
    queue=parse_queue([])
    plan=list(jobs(queue))
    assert len(plan)==24 and sum(len(trials) for _,trials in plan)==72
    for _,trials in plan:
        for trial in trials:
            args=parse_args(trial['options']);recipe=contract(args)
            assert recipe['lora'] is None and recipe['prompt']['effective_tokens']==16
            assert recipe['budget']['effective_batch']==128
            assert recipe['scope']=='shallow_input_prompt_plus_full_pretrained_shared_projector'
    args=args_for(tmp_path,'fedpgp_vlm',selection_policy='objective')
    assert contract(args)['selection_metric']=='P_val'


def test_prompt_main_resume_and_prediction_records(tmp_path):
    Image.new('RGB',(8,6)).save(tmp_path/'image.png')
    args=args_for(tmp_path/'run','fedpgp_vlm',data_root=tmp_path,rounds=3)
    sources={c:{split:records(n) for split in ('train','validation','test')} for c,n in [(0,2),(1,3)]}
    data=(sources,records(2),{'actual_train_counts':{0:2,1:3}})
    assert run(args,data,{'tiny':True},TinyPrompt,stop_after=1) is None
    args.resume=True
    result=run(args,data,{'tiny':True},TinyPrompt)
    assert result['best_round']==1 and result['stopped_round']==3
    assert result['protocol']['lora'] is None and result['metrics']['U']['All']['count']==2
    prediction=json.loads((args.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert prediction['prompt_mode']=='shared' and prediction['soft_prompt_tokens']==16
    state=torch.load(args.output/'best.pth',weights_only=False)['method']
    assert state['private'][0].keys()=={'prompt_bank.U','prompt_bank.V'}
