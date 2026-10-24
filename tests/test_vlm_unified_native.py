"""Run each official llava package in its own process using small random models.

The official tokenizer, CLIP processor, multimodal packing, Mistral attention and
generation paths are exercised. This does not claim to test the 7B weights.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]


def probe(backbone,directory):
    sys.path.insert(0,str(ROOT))
    import torch
    from PIL import Image
    from transformers import AutoTokenizer, CLIPVisionConfig, CLIPVisionModel, CLIPImageProcessor, MistralForCausalLM
    from main_vlm import parse_args
    from network.VLM.unified import UnifiedLLaVA, native_import, OverlengthError
    from util.vlm.protocol import BACKBONES, configure_precision
    torch.set_num_threads(2);configure_precision(19)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    vision_path=directory/'vision'
    vision_config=CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                                  num_attention_heads=4,image_size=336,patch_size=14)
    CLIPVisionModel(vision_config).save_pretrained(vision_path)
    processor=CLIPImageProcessor.from_pretrained(ROOT/'checkpoints/VLM/clip-vit-large-patch14-336',local_files_only=True)
    processor.save_pretrained(vision_path)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/VLM'/BACKBONES[backbone]['model'].split('/')[-1],
                                            use_fast=False,local_files_only=True)
    native=native_import(ROOT/'checkpoints/VLM/sources'/BACKBONES[backbone]['source_dir'])
    rows=[dict(id='wide',pil_image=Image.new('RGB',(80,40),(70,110,80)),question='Is this normal?',answer='yes',language='en'),
          dict(id='tall',pil_image=Image.new('RGB',(39,90),(200,110,80)),question='这是什么？',answer='肾',language='zh')]
    report={}
    for method in ('fedavg_vlm','fedavglora_vlm','fedsalora_vlm','fedpego_vlm'):
        args=parse_args(['--backbone',backbone,'--alg',method,'--device',os.environ.get('VLM_TEST_DEVICE','cpu'),
                         '--smoke_samples','2','--rounds','2'])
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
        if hasattr(model.model,'image_newline'):
            torch.nn.init.normal_(model.model.image_newline,std=.01)
        if method=='fedavg_vlm':
            # Native delayed loading must not discard the checkpoint's trained CLIP.
            first=next(model.get_vision_tower().parameters())
            with torch.no_grad():first.fill_(.123456)
            expected=first.detach().clone()
            checkpoint=directory/'pretrained'
            model.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
            args.model_path=checkpoint;args.vision_path=vision_path
            wrapped=UnifiedLLaVA(args)
            model=wrapped.hf_model
            assert torch.equal(next(model.get_vision_tower().parameters()).detach().cpu(),expected)
        else:wrapped=UnifiedLLaVA(args,model,tokenizer,processor)
        wrapped.train_mode()
        expected_tokens=0
        for row in rows:
            ids,labels,_,prefix=wrapped.encode(row,True)
            assert (labels[:prefix]==-100).all() and labels[-1].item()==tokenizer.eos_token_id
            assert ids[-1].item()==tokenizer.eos_token_id
            expected_tokens+=int((labels!=-100).sum())
            for token in labels[labels!=-100].tolist():
                assert tokenizer.decode([token],skip_special_tokens=False,clean_up_tokenization_spaces=False).strip()
        loss,tokens,metadata=wrapped.loss_sum(rows);loss.backward()
        assert tokens==expected_tokens
        assert loss.dtype==torch.float32 and torch.isfinite(loss)
        trainable={n:p for n,p in wrapped.named_parameters() if p.requires_grad}
        assert all(p.dtype==torch.float32 for p in trainable.values())
        assert all(p.grad is None or p.grad.dtype==torch.float32 for p in trainable.values())
        vision_grads=[p.grad for p in model.get_vision_tower().parameters()]
        if method=='fedavg_vlm':assert any(g is not None and torch.count_nonzero(g) for g in vision_grads)
        else:
            assert all(g is None for g in vision_grads)
            assert all('lora_' in n or 'mm_projector.' in n for n in trainable)
            assert any(p.grad is not None and torch.count_nonzero(p.grad) for n,p in trainable.items() if n.endswith('lora_B'))
            assert len(wrapped.layout)==14
            if hasattr(model.model,'image_newline'):assert not model.model.image_newline.requires_grad
        assert model.config.tokenizer_model_max_length is None
        if backbone=='llava_med':assert all(m['visual_tokens']==576 for m in metadata)
        else:assert all(m['visual_tokens']>576 for m in metadata)
        assert 'Answer the question using a single word or phrase.' in metadata[0]['prompt']
        assert '请用一个词或简短短语回答问题。' in metadata[1]['prompt']
        assert 'yes' not in metadata[0]['prompt']
        if method=='fedavglora_vlm':
            model.eval()
            with torch.no_grad(),wrapped.autocast():
                embeds,mask,positions,labels,meta=wrapped.prepare([rows[0]],False)
                native_tokens=MistralForCausalLM.generate(model,inputs_embeds=embeds,attention_mask=mask,
                    max_new_tokens=64,do_sample=False,num_beams=1,num_return_sequences=1,
                    repetition_penalty=1.,no_repeat_ngram_size=0,use_cache=True,pad_token_id=tokenizer.pad_token_id)
            prediction=wrapped.generate_one(rows[0])
            assert prediction['generated_token_ids']==native_tokens[0,1:].tolist()
            assert prediction['generated_token_count']==len(prediction['generated_token_ids'])
            args.max_length=100
            try:wrapped.loss_sum(rows)
            except OverlengthError as error:assert 'no tokens truncated' in str(error)
            else:raise AssertionError('Expanded sequence limit was silently ignored')
        report[method]={'loss':float(loss.detach()),'answer_tokens':tokens,
            'visual_tokens':[m['visual_tokens'] for m in metadata], 'trainable':sum(p.numel() for p in trainable.values())}
        del wrapped,model
    print(json.dumps(report))


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
def test_native_backbones(backbone,tmp_path):
    from util.vlm.protocol import BACKBONES
    assets=ROOT/'checkpoints/VLM'
    if not (assets/BACKBONES[backbone]['model'].split('/')[-1]/'tokenizer.model').exists():
        pytest.skip('Run tools/vlm/prepare_vlm_unified_assets.py --metadata_only for native integration tests')
    env=dict(os.environ,OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    result=subprocess.run([sys.executable,__file__,'--probe',backbone,str(tmp_path)],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    report=json.loads(result.stdout.splitlines()[-1]);assert len(report)==4


if __name__=='__main__':probe(sys.argv[2],sys.argv[3])
