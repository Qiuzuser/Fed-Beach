"""Native Med/NeXT integration using real tokenizers and small random backbones."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


def probe(backbone,directory,method='fedavgadapter_vlm'):
    sys.path.insert(0,str(ROOT))
    import torch
    from PIL import Image
    from transformers import AutoTokenizer,CLIPVisionConfig,CLIPVisionModel,CLIPImageProcessor,MistralForCausalLM
    from main_vlm import parse_args
    from network.VLM.unified import native_import,OverlengthError
    from network.VLM.unified_adapter import AdapterLLaVA,BottleneckAdapter
    from alg.VLM.unified_adapter import FedAvgAdapter
    from alg.VLM.ditto_adapter import DittoAdapter
    from alg.VLM.feddgga_adapter import FedDGGAAdapter
    from util.vlm.protocol import BACKBONES,configure_precision,cpu_copy,rng_state,restore_rng

    torch.set_num_threads(2);configure_precision(41)
    directory=Path(directory);vision_path=directory/'vision'
    vision_config=CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                                  num_attention_heads=4,image_size=336,patch_size=14)
    CLIPVisionModel(vision_config).save_pretrained(vision_path)
    processor=CLIPImageProcessor.from_pretrained(ROOT/'checkpoints/VLM/clip-vit-large-patch14-336',local_files_only=True)
    processor.save_pretrained(vision_path)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1],
                                            use_fast=False,local_files_only=True)
    native=native_import(ROOT/'checkpoints/VLM/sources'/BACKBONES[backbone]['source_dir'])
    args=parse_args(['--alg',method,'--backbone',backbone,'--device',os.environ.get('VLM_TEST_DEVICE','cpu'),
                     '--smoke_samples','2','--rounds','3','--accumulation','1'])
    args.expected_layers=2
    config=native.LlavaMistralConfig(vocab_size=32000,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=1,mm_hidden_size=16,mm_projector_type='mlp2x_gelu',
        mm_vision_tower=str(vision_path),mm_vision_select_layer=-2,mm_vision_select_feature='patch',
        image_aspect_ratio='pad' if backbone=='llava_med' else 'anyres',
        mm_patch_merge_type='flat' if backbone=='llava_med' else 'spatial_unpad',
        image_grid_pinpoints=[[336,672],[672,336],[672,672],[1008,336],[336,1008]],
        tokenizer_padding_side='right' if backbone=='llava_med' else 'left',tokenizer_model_max_length=12,
        attention_dropout=.1,sliding_window=None,bos_token_id=1,eos_token_id=2,pad_token_id=0)
    model=native.LlavaMistralForCausalLM(config)
    if not model.get_vision_tower().is_loaded:model.get_vision_tower().load_model()
    if hasattr(model.model,'image_newline'):torch.nn.init.normal_(model.model.image_newline,std=.01)
    projector_initial=cpu_copy(model.model.mm_projector.state_dict())
    original_count=sum(p.numel() for p in model.parameters())
    wrapped=AdapterLLaVA(args,model,tokenizer,processor)
    assert wrapped.reference_parameters==original_count
    for name,value in projector_initial.items():assert torch.equal(value,model.model.mm_projector.state_dict()[name].cpu())
    rows=[dict(id='wide',pil_image=Image.new('RGB',(80,40),(90,150,80)),question='Is this normal?',answer='yes',language='en'),
          dict(id='tall',pil_image=Image.new('RGB',(39,90),(180,110,60)),question='What tissue is it?',answer='renal cortex',language='en')]
    frozen={n:cpu_copy(p) for n,p in wrapped.named_parameters() if not p.requires_grad}
    initial={n:cpu_copy(p) for n,p in wrapped.named_parameters() if p.requires_grad}

    # Stochastic dropout must replay the same RNG during checkpoint recomputation.
    wrapped.train_mode()
    adapters=[m for m in model.modules() if isinstance(m,BottleneckAdapter)]
    assert len(adapters)==2 and all(m.dropout.training and m.dropout.p==.05 for m in adapters)
    assert all(not layer.self_attn.training for layer in model.model.layers)
    random_state=rng_state()
    loss,count,metadata=wrapped.loss_sum(rows);loss.backward()
    grads={n:cpu_copy(p.grad) for n,p in wrapped.named_parameters() if p.requires_grad}
    assert all(value is not None and torch.count_nonzero(value) for value in grads.values())
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable();args.gradient_checkpointing=False;wrapped.train_mode()
    restore_rng(random_state)
    ordinary,ordinary_count,_=wrapped.loss_sum(rows);ordinary.backward()
    torch.testing.assert_close(loss,ordinary,atol=0,rtol=0)
    assert count==ordinary_count
    for n,p in wrapped.named_parameters():
        if p.requires_grad:torch.testing.assert_close(p.grad.cpu(),grads[n],atol=0,rtol=0)
    model.zero_grad(set_to_none=True)
    args.gradient_checkpointing=True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    # Observe the real decoder residual, rather than relying on the wrapper alone.
    captured={};handles=[]
    for index,layer in enumerate(model.model.layers):
        captured[index]={}
        def before_norm(module,inputs,index=index):captured[index]['x']=inputs[0].detach().clone()
        def after_linear(module,inputs,output,index=index):captured[index]['u']=output.detach().clone()
        def after_adapter(module,inputs,output,index=index):captured[index]['delta']=output.detach().clone()
        def after_block(module,inputs,output,index=index):captured[index]['y']=output[0].detach().clone()
        handles.extend([layer.post_attention_layernorm.register_forward_pre_hook(before_norm),
            layer.mlp.down_proj.linear.register_forward_hook(after_linear),
            layer.mlp.down_proj.adapter.register_forward_hook(after_adapter),layer.register_forward_hook(after_block)])
    model.eval()
    with torch.no_grad():wrapped.loss_sum(rows)
    for values in captured.values():
        expected=values['x']+(values['u']+values['delta'].to(values['u'].dtype))
        torch.testing.assert_close(values['y'],expected,rtol=0,atol=0)
    for handle in handles:handle.remove()

    engine={'ditto_vlm':DittoAdapter,'fedavgadapter_vlm':FedAvgAdapter,
            'feddgga_vlm':FedDGGAAdapter}[method](args,wrapped,{0:2,1:1})
    for round_idx in range(3):
        engine.train_client(0,[rows],round_idx)
        if method=='feddgga_vlm':engine.observe_client_validation(0,{'All':{'accuracy':.5,'count':2}},0.)
        engine.train_client(1,[[rows[0]]],round_idx)
        if method=='feddgga_vlm':engine.observe_client_validation(1,{'All':{'accuracy':1.,'count':2}},0.)
        personal=cpu_copy(engine.personal_states) if method=='ditto_vlm' else None
        engine.aggregate()
        if method=='feddgga_vlm':
            engine.adjust_aggregation_weights(round_idx,{0:{'All':{'accuracy':1.,'count':2}},
                                                        1:{'All':{'accuracy':.5,'count':2}}})
            assert engine.ga_weights[1]>engine.ga_weights[0]
        if personal is not None:
            for client,state in personal.items():
                for name,value in state.items():assert torch.equal(value,engine.personal_states[client][name])
    for name,p in wrapped.named_parameters():
        if name in frozen:
            assert not p.requires_grad and p.grad is None and torch.equal(p.cpu(),frozen[name])
        else:
            assert p.dtype==torch.float32 and ('.adapter.' in name or 'mm_projector.' in name)
            assert not torch.equal(p.detach().cpu(),initial[name]),name
    assert all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32
               for opt in engine.optimizers.values() for v in opt['state'].values())
    global_prediction=engine.global_model().generate_one(rows[0])
    assert all(not m.dropout.training for m in adapters)
    for client in engine.counts:
        prediction=engine.personal_model(client).generate_one(rows[0])
        if method!='ditto_vlm':
            assert prediction['generated_token_ids']==global_prediction['generated_token_ids']
        else:
            for name,p in engine.params.items():assert torch.equal(p.detach().cpu(),engine.personal_states[client][name])
            assert any(not torch.equal(value,engine.global_state[n]) for n,value in engine.personal_states[client].items()
                       if 'mm_projector.' in n)
            with torch.no_grad(),wrapped.autocast():
                embeds,mask,_,_,_=wrapped.prepare([rows[0]],False)
                private_official=MistralForCausalLM.generate(model,inputs_embeds=embeds,attention_mask=mask,
                    max_new_tokens=64,do_sample=False,num_beams=1,num_return_sequences=1,use_cache=True,
                    repetition_penalty=1.,no_repeat_ngram_size=0,pad_token_id=tokenizer.pad_token_id)
            assert prediction['generated_token_ids']==private_official[0,1:].tolist()
    if method=='ditto_vlm':
        assert all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32
                   for opt in engine.personal_optimizers.values() for v in opt['state'].values())
        saved=cpu_copy(engine.state_dict())
        engine.load_state_dict(saved)
        for client,state in saved['personal'].items():
            for name,value in state.items():assert torch.equal(value,engine.personal_states[client][name])
    if method=='feddgga_vlm':
        saved=cpu_copy(engine.state_dict());engine.load_state_dict(saved)
        assert engine.ga_weights==saved['ga']['weights'] and len(engine.ga_history)==3
    engine.global_model()
    with torch.no_grad(),wrapped.autocast():
        embeds,mask,positions,labels,packed=wrapped.prepare([rows[0]],False)
        official=MistralForCausalLM.generate(model,inputs_embeds=embeds,attention_mask=mask,
            max_new_tokens=64,do_sample=False,num_beams=1,num_return_sequences=1,use_cache=True,
            repetition_penalty=1.,no_repeat_ngram_size=0,pad_token_id=tokenizer.pad_token_id)
    assert global_prediction['generated_token_ids']==official[0,1:].tolist()
    assert all(m['visual_tokens']==576 for m in metadata) if backbone=='llava_med' else all(m['visual_tokens']>576 for m in metadata)
    assert 'Answer the question using a single word or phrase.' in global_prediction['prompt']
    assert 'yes' not in global_prediction['prompt']
    args.max_length=global_prediction['prompt_tokens']+63
    try:wrapped.generate_one(rows[0])
    except OverlengthError:pass
    else:raise AssertionError('Visual sequence overflow was silently accepted')
    print(json.dumps({'backbone':backbone,'method':method,'device':str(wrapped.device),'small_random_backbone':True,
        'adapter_count':len(adapters),'answer_tokens':count,'loss':float(loss.detach()),
        'checkpointing_gradients_exact':True,'frozen_parameters_unchanged':True,
        'P_equals_G':method!='ditto_vlm', 'ga_feedback_synthetic':method=='feddgga_vlm',
        'personal_projector_retained':method=='ditto_vlm',
        'greedy_matches_native':True,'visual_tokens':[m['visual_tokens'] for m in metadata],
        'generation_tokens':global_prediction['generated_token_count'],'efficiency':engine.efficiency()}))


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
@pytest.mark.parametrize('method',['fedavgadapter_vlm','ditto_vlm','feddgga_vlm'])
def test_native_adapter_backends(backbone,method,tmp_path):
    from util.vlm.protocol import BACKBONES
    if not (ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1]/'tokenizer.model').exists():
        pytest.skip('Pinned tokenizer/processor metadata is required')
    result=subprocess.run([sys.executable,__file__,'--probe',backbone,str(tmp_path),method],cwd=ROOT,
        env=dict(os.environ,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false'),capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    report=json.loads(result.stdout.splitlines()[-1])
    assert report['personal_projector_retained'] if method=='ditto_vlm' else report['P_equals_G']


if __name__=='__main__':
    probe(sys.argv[2],sys.argv[3],sys.argv[4] if len(sys.argv)>4 else 'fedavgadapter_vlm')
