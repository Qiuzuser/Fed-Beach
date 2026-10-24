"""Official Med/NeXT packing and Mistral execution, using small random weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]


def probe(backbone,directory):
    sys.path.insert(0,str(ROOT))
    import gc
    from unittest.mock import patch
    import torch
    from PIL import Image
    from transformers import AutoTokenizer,CLIPVisionConfig,CLIPVisionModel,CLIPImageProcessor,MistralForCausalLM
    from main_vlm import parse_args
    from network.VLM.unified import native_import,OverlengthError
    from network.VLM.unified_prompt import PromptLLaVA
    from alg.VLM.unified_prompt import FederatedPrompt
    from util.vlm.protocol import BACKBONES,configure_precision,cpu_copy
    torch.set_num_threads(2)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    vision_path=directory/'vision'
    CLIPVisionModel(CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=4,image_size=336,patch_size=14)).save_pretrained(vision_path)
    processor=CLIPImageProcessor.from_pretrained(ROOT/'checkpoints/VLM/clip-vit-large-patch14-336',local_files_only=True)
    processor.save_pretrained(vision_path)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1],use_fast=False,local_files_only=True)
    native=native_import(ROOT/'checkpoints/VLM/sources'/BACKBONES[backbone]['source_dir'])
    rows=[dict(id='wide',pil_image=Image.new('RGB',(80,40),(90,150,80)),question='Is this normal?',answer='yes',language='en'),
          dict(id='tall',pil_image=Image.new('RGB',(39,90),(180,110,60)),question='What tissue is it?',answer='renal cortex',language='en')]
    report={}
    for method in ('promptfl_vlm','fedpgp_vlm','trip_vlm'):
        for mode in ('trainable',):
            configure_precision(23)
            args=parse_args(['--alg',method,'--backbone',backbone,'--prompt_projector',mode,
                '--device',os.environ.get('VLM_TEST_DEVICE','cpu'),'--smoke_samples','2','--rounds','2',
                '--accumulation','1','--trip_cluster_iters','3'])
            args.expected_layers=2
            config=native.LlavaMistralConfig(vocab_size=32000,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=1,mm_hidden_size=16,mm_projector_type='mlp2x_gelu',
                mm_vision_tower=str(vision_path),mm_vision_select_layer=-2,mm_vision_select_feature='patch',
                image_aspect_ratio='pad' if backbone=='llava_med' else 'anyres',
                mm_patch_merge_type='flat' if backbone=='llava_med' else 'spatial_unpad',
                image_grid_pinpoints=[[336,672],[672,336],[672,672],[1008,336],[336,1008]],
                tokenizer_padding_side='right' if backbone=='llava_med' else 'left',
                tokenizer_model_max_length=12,attention_dropout=0.,sliding_window=None,
                bos_token_id=1,eos_token_id=2,pad_token_id=0)
            model=native.LlavaMistralForCausalLM(config)
            if not model.get_vision_tower().is_loaded:model.get_vision_tower().load_model()
            if hasattr(model.model,'image_newline'):torch.nn.init.normal_(model.model.image_newline,std=.01)
            wrapped=PromptLLaVA(args,model,tokenizer,processor)
            before={name:cpu_copy(p) for name,p in model.named_parameters()}
            prompt_before=cpu_copy(wrapped.prompt_bank.state_dict())
            with wrapped.autocast():packed=wrapped.prepare(rows,True)
            for i,meta in enumerate(packed[-1]):
                assert meta['soft_prompt_tokens']==16
                assert int(packed[1][i].sum())==meta['expanded_tokens']
                labels=packed[3][i,packed[1][i].bool()]
                start=meta['soft_prompt_start']
                assert (labels[start:start+16]==-100).all()
                assert int((labels!=-100).sum())==int((wrapped.encode(rows[i],True)[1]!=-100).sum())
                assert meta['visual_tokens']==576 if backbone=='llava_med' else meta['visual_tokens']>576
            engine=FederatedPrompt(args,wrapped,{0:2})
            teacher_before=wrapped.fixed_state()
            for round_idx in range(2):
                stats=engine.train_client(0,[rows],round_idx);engine.aggregate()
            assert any(not torch.equal(value,wrapped.prompt_bank.state_dict()[name].detach().cpu())
                       for name,value in prompt_before.items() if name!='route_keys')
            for name,p in model.named_parameters():
                trainable=mode=='trainable' and 'mm_projector.' in name
                assert p.requires_grad==trainable
                assert p.dtype==(torch.float32 if trainable else torch.bfloat16)
                if not trainable:assert torch.equal(p.detach().cpu(),before[name]) and p.grad is None
            if mode=='trainable':
                assert any(not torch.equal(p.detach().cpu(),before[n]) for n,p in model.named_parameters() if 'mm_projector.' in n)
            wrapped.load_fixed_state(teacher_before)
            saved=cpu_copy(engine.state_dict());engine.load_state_dict(saved)
            assert all(p.dtype==torch.float32 for p in wrapped.prompt_bank.parameters())
            assert all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32 for v in engine.optimizers[0]['state'].values())
            if method=='trip_vlm':
                with patch.object(wrapped.prompt_bank,'route',wraps=wrapped.prompt_bank.route) as routing:
                    output=wrapped.generate_one(rows[0]);assert routing.call_count==1
                assert len(output['prompt_route_weights'])==4
                assert abs(sum(output['prompt_route_weights'])-1)<1e-5
            else:output=wrapped.generate_one(rows[0])
            assert output['soft_prompt_tokens']==16 and 1<=output['generated_token_count']<=64
            if method in ('promptfl_vlm','fedpgp_vlm','trip_vlm'):
                with torch.no_grad(),wrapped.autocast():
                    embeds,mask,positions,_,_=wrapped.prepare([rows[0]],False)
                    tokens=MistralForCausalLM.generate(model,inputs_embeds=embeds,attention_mask=mask,
                        max_new_tokens=64,do_sample=False,num_beams=1,num_return_sequences=1,use_cache=True,
                        repetition_penalty=1.,no_repeat_ngram_size=0,pad_token_id=tokenizer.pad_token_id)
                assert output['generated_token_ids']==tokens[0,1:].tolist()
            args.max_length=output['prompt_tokens']+64-1
            try:wrapped.generate_one(rows[0])
            except OverlengthError as error:assert 'soft_prompt=16' in str(error)
            else:raise AssertionError('Soft prompt overflow was not rejected')
            report[method+'/'+mode]={'task_loss':stats['answer_loss'],'loss_components':stats['loss_components'],
                'visual_tokens':output['visual_tokens'],'soft_prompt_tokens':16,'generation_tokens':output['generated_token_count'],
                'projector_updated':True,'fixed_reference_unchanged':True,'greedy_matches_native':True,
                'complete_checkpoint_restored':True,'selection_metric':engine.experiment_contract()['selection_metric']}
            del engine,wrapped,model,packed
            gc.collect()
    print(json.dumps(report))


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
def test_native_prompt_backends(backbone,tmp_path):
    from util.vlm.protocol import BACKBONES
    if not (ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1]/'tokenizer.model').exists():
        pytest.skip('Pinned tokenizer/processor metadata is required')
    result=subprocess.run([sys.executable,__file__,'--probe',backbone,str(tmp_path)],cwd=ROOT,
        env=dict(os.environ,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false'),capture_output=True,text=True,timeout=360)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert len(json.loads(result.stdout.splitlines()[-1]))==3


if __name__=='__main__':probe(sys.argv[2],sys.argv[3])
