"""Small native Med/NeXT BF16 models: complete graph, partial updates and greedy."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


def probe(backbone,directory):
    sys.path.insert(0,str(ROOT))
    import copy
    import torch
    from PIL import Image
    from transformers import AutoTokenizer,CLIPVisionConfig,CLIPVisionModel,CLIPImageProcessor,MistralForCausalLM
    from main_vlm import parse_args
    from network.VLM.unified import native_import,OverlengthError
    from network.VLM.fedspu import FedSPULLaVA,MistralNeuronSelector
    from alg.VLM.fedspu import FedSPUVLM
    from util.vlm.fedspu import RoundMaskedAdamW,index_tuple
    from util.vlm.protocol import BACKBONES,configure_precision,cpu_copy

    torch.set_num_threads(2);configure_precision(71)
    directory=Path(directory);vision_path=directory/'vision'
    CLIPVisionModel(CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=4,image_size=336,patch_size=14)).save_pretrained(vision_path)
    processor=CLIPImageProcessor.from_pretrained(ROOT/'checkpoints/VLM/clip-vit-large-patch14-336',local_files_only=True)
    processor.save_pretrained(vision_path)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1],
                                            use_fast=False,local_files_only=True)
    native=native_import(ROOT/'checkpoints/VLM/sources'/BACKBONES[backbone]['source_dir'])
    args=parse_args(['--alg','fedspu_vlm','--backbone',backbone,'--device',os.environ.get('VLM_TEST_DEVICE','cpu'),
                     '--smoke_samples','2','--rounds','3','--accumulation','1'])
    args.expected_layers=2
    cfg=native.LlavaMistralConfig(vocab_size=32000,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=1,mm_hidden_size=16,mm_projector_type='mlp2x_gelu',
        mm_vision_tower=str(vision_path),mm_vision_select_layer=-2,mm_vision_select_feature='patch',
        image_aspect_ratio='pad' if backbone=='llava_med' else 'anyres',
        mm_patch_merge_type='flat' if backbone=='llava_med' else 'spatial_unpad',
        image_grid_pinpoints=[[336,672],[672,336],[672,672],[1008,336],[336,1008]],
        tokenizer_padding_side='right' if backbone=='llava_med' else 'left',tokenizer_model_max_length=12,
        attention_dropout=0.,sliding_window=None,bos_token_id=1,eos_token_id=2,pad_token_id=0)
    model=native.LlavaMistralForCausalLM(cfg)
    if not model.get_vision_tower().is_loaded:model.get_vision_tower().load_model()
    if hasattr(model.model,'image_newline'):torch.nn.init.normal_(model.model.image_newline,std=.01)
    original={n:id(p) for n,p in model.named_parameters()}
    projector_initial=cpu_copy(model.model.mm_projector.state_dict())
    wrapped=FedSPULLaVA(args,model,tokenizer,processor)
    assert original=={n:id(p) for n,p in model.named_parameters()}
    for n,v in projector_initial.items():assert torch.equal(v,model.model.mm_projector.state_dict()[n].cpu())
    frozen={n:cpu_copy(p) for n,p in wrapped.named_parameters() if not p.requires_grad}
    rows=[dict(id='wide',pil_image=Image.new('RGB',(80,40),(90,150,80)),question='Is this normal?',answer='yes',language='en'),
          dict(id='tall',pil_image=Image.new('RGB',(39,90),(180,110,60)),question='What tissue?',answer='renal cortex',language='en')]
    reference=copy.deepcopy(wrapped);reference.args.gradient_checkpointing=False
    reference.hf_model.gradient_checkpointing_disable()
    selector=MistralNeuronSelector(wrapped,args.spu_target_fraction)
    selection=selector.sample(torch.Generator().manual_seed(77));gradients=[]
    for current in (wrapped,reference):
        current.train_mode()
        params={n:p for n,p in current.named_parameters() if p.requires_grad}
        worker=RoundMaskedAdamW(params,selector.coordinates(selection,current.device),args.lr)
        try:
            loss,count,metadata=current.loss_sum(rows);loss.backward()
            gradients.append({n:cpu_copy(p.grad) for n,p in worker.active.items()})
            assert all(p.grad is None for p in params.values())
            assert all(p.dtype==torch.float32 for p in worker.active.values())
        finally:worker.close()
    for n,g in gradients[0].items():
        assert g is not None and torch.isfinite(g).all()
        torch.testing.assert_close(g,gradients[1][n],atol=0,rtol=0)
    assert any(torch.count_nonzero(g) for n,g in gradients[0].items() if 'mm_projector.' in n)
    del reference,gradients,worker
    engine=FedSPUVLM(args,wrapped,{0:2,1:1})
    for t in range(3):
        for c,local_rows in ((0,rows),(1,rows[:1])):
            history=cpu_copy(engine.client_states[c])
            coordinates=engine.selector.coordinates(engine.masks[c])
            engine.train_client(c,[local_rows],t)
            for n,p in engine.params.items():
                if n in coordinates:
                    mask=torch.zeros(p.shape,dtype=torch.bool);mask[index_tuple(coordinates[n])]=True
                    assert torch.equal(p.detach().cpu()[~mask],history[n][~mask])
            assert engine.last_components[c]['adam_step_max']==1
        engine.aggregate()
    saved=cpu_copy(engine.state_dict());engine.load_state_dict(saved)
    assert engine.optimizer is None and saved['optimizer_states']=={}
    for n,p in wrapped.named_parameters():
        if n in frozen:assert p.grad is None and torch.equal(p.detach().cpu(),frozen[n])
    global_prediction=engine.global_model().generate_one(rows[0])
    with torch.no_grad(),wrapped.autocast():
        embeds,mask,_,_,_=wrapped.prepare([rows[0]],False)
        official=MistralForCausalLM.generate(model,inputs_embeds=embeds,attention_mask=mask,
            max_new_tokens=64,do_sample=False,num_beams=1,num_return_sequences=1,use_cache=True,
            repetition_penalty=1.,no_repeat_ngram_size=0,pad_token_id=tokenizer.pad_token_id)
    assert global_prediction['generated_token_ids']==official[0,1:].tolist()
    for c in engine.counts:
        personal=engine.personal_model(c)
        for n in engine.llm_names:assert torch.equal(engine.params[n].detach().cpu(),engine.client_states[c][n])
        prediction=personal.generate_one(rows[0]);assert prediction['generated_token_count']<=64
    assert any(not torch.equal(engine.client_states[0][n],engine.client_states[1][n]) for n in engine.llm_names)
    assert all(m['visual_tokens']==576 for m in metadata) if backbone=='llava_med' else all(m['visual_tokens']>576 for m in metadata)
    args.max_length=global_prediction['prompt_tokens']+63
    try:wrapped.generate_one(rows[0])
    except OverlengthError:pass
    else:raise AssertionError('Expanded visual sequence silently truncated')
    print(json.dumps({'backbone':backbone,'method':'fedspu_vlm','device':str(wrapped.device),'small_random_backbone':True,
        'no_added_model_parameters':True,'checkpointing_gradients_exact':True,'frozen_weights_unchanged':True,
        'inactive_coordinates_unchanged':True,'private_histories_retained':True,'optimizer_reset_each_round':True,
        'greedy_matches_native':True,'visual_tokens':[m['visual_tokens'] for m in metadata],
        'efficiency':engine.efficiency()}))


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
def test_native_fedspu(backbone,tmp_path):
    from util.vlm.protocol import BACKBONES
    if not (ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1]/'tokenizer.model').exists():
        pytest.skip('Pinned local tokenizer/processor metadata is required')
    result=subprocess.run([sys.executable,__file__,'--probe',backbone,str(tmp_path)],cwd=ROOT,
        env=dict(os.environ,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false'),capture_output=True,text=True,timeout=240)
    assert result.returncode==0,result.stdout+'\n'+result.stderr


if __name__=='__main__':probe(sys.argv[2],sys.argv[3])
