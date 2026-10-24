"""Check full 7B parameter shapes on meta tensors; does not load 7B weights."""
import gc
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
import torch
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel
import main_vlm
from network.VLM.unified import native_import, apply_scope
from network.VLM.unified_prompt import freeze_scope, PromptBank
from network.VLM.unified_adapter import apply_adapter_scope
from network.VLM.unified_selective import apply_selective_scope
from network.VLM.fedspu import apply_fedspu_scope, MistralNeuronSelector
from util.vlm.registry import METHODS, family_for

torch.set_num_threads(2)
backbone = sys.argv[1]
base_args = main_vlm.parse_args(['--backbone', backbone, '--device', 'cpu'])
native = native_import(base_args.source_path)
config = native.LlavaMistralConfig.from_pretrained(base_args.model_path, local_files_only=True)
config.mm_vision_tower = str(base_args.vision_path.resolve())
vision = CLIPVisionConfig.from_pretrained(base_args.vision_path, local_files_only=True)
assert (config.hidden_size, config.intermediate_size, config.num_hidden_layers,
        config.num_attention_heads, config.num_key_value_heads, config.mm_hidden_size) == (4096,14336,32,32,8,1024)
assert (vision.image_size, vision.patch_size, vision.hidden_size) == (336,14,1024)
report = {'backbone':backbone, 'mode':'full_shape_meta_model_without_pretrained_weights', 'methods':{}}
for method in METHODS:
    args = main_vlm.parse_args(['--backbone',backbone,'--alg',method,'--device','cpu'])
    build_config = copy.deepcopy(config)
    # NeXT's released config eagerly loads the vision checkpoint even with
    # delay_load=True. For this shape-only inspection, attach a meta vision
    # tower explicitly and restore the flag after construction.
    build_config.unfreeze_mm_vision_tower = False
    with torch.device('meta'):
        hf_model = native.LlavaMistralForCausalLM(build_config)
        tower = hf_model.get_vision_tower()
        tower.vision_tower = CLIPVisionModel(vision)
        tower.is_loaded = True
    hf_model.config.unfreeze_mm_vision_tower = getattr(config,'unfreeze_mm_vision_tower',False)
    family = family_for(method)
    wrapped = nn.Module()
    wrapped.hf_model = hf_model
    if family == 'full_lora':
        reference, layout = apply_scope(hf_model, method, args.seed)
    elif family == 'prompt':
        reference, layout = freeze_scope(hf_model, args)
        wrapped.prompt_bank = PromptBank(args,4096,1024)
    elif family == 'adapter':
        reference, layout = apply_adapter_scope(hf_model,method,args.seed)
    else:
        scope = apply_fedspu_scope if method == 'fedspu_vlm' else apply_selective_scope
        reference, layout = scope(hf_model,method,args.seed)
    trainable = {n:p for n,p in wrapped.named_parameters() if p.requires_grad}
    assert trainable and all(p.dtype == torch.float32 for p in trainable.values())
    projector = {n:p for n,p in trainable.items() if 'mm_projector.' in n}
    assert len(projector) == 4
    projector_count = sum(p.numel() for p in projector.values())
    assert projector_count == 20979712
    row = {'reference_parameters':reference, 'projector_parameters':projector_count,
           'enabled_parameters':sum(p.numel() for p in trainable.values()), 'scope_checked':True}
    if method != 'fedavg_vlm':
        assert all(not p.requires_grad for p in hf_model.get_vision_tower().parameters())
        assert not hf_model.model.embed_tokens.weight.requires_grad
        assert not hf_model.model.norm.weight.requires_grad
        assert not hf_model.lm_head.weight.requires_grad
        if hasattr(hf_model.model,'image_newline'):assert not hf_model.model.image_newline.requires_grad
    if family == 'full_lora' and method != 'fedavg_vlm':
        assert len(layout) == 224
        for entry in layout:
            assert sum(entry['ranks']) == 16 and entry['scale'] == 1.
            if '.k_proj' in entry['target'] or '.v_proj' in entry['target']:assert entry['output'] == 1024
        assert all('lora_A' in n or 'lora_B' in n or 'mm_projector.' in n for n in trainable)
        row['LoRA_targets'] = len(layout)
    elif family == 'prompt':
        assert all(n.startswith('prompt_bank.') or 'mm_projector.' in n for n in trainable)
        row['effective_prompt_shape'] = [16,4096]
        if method == 'trip_vlm':assert wrapped.prompt_bank.experts.shape == (4,16,4096)
    elif family == 'adapter':
        assert len(layout) == 32
        assert all('.adapter.' in n or 'mm_projector.' in n for n in trainable)
        if method == 'ditto_vlm':row['logical_two_branch_parameters'] = 2*row['enabled_parameters']
    elif family == 'selective':
        assert all('model.layers.' in n or 'mm_projector.' in n for n in trainable)
        row['candidate_blocks'] = [entry['block'] for entry in layout]
        if method == 'spider_vlm':assert row['candidate_blocks'] == [30,31]
        elif method == 'selectivelayer_vlm':
            row['active_parameters_per_client_round'] = projector_count + sum(
                p.numel() for n,p in trainable.items() if n.startswith(('hf_model.model.layers.0.','hf_model.model.layers.1.')))
        else:
            selector = MistralNeuronSelector(wrapped,args.spu_target_fraction)
            row['active_parameters_per_client_round'] = selector.active_count + selector.always_count
            row['calibrated_neuron_fraction'] = selector.rate
            row['active_LLM_scalar_fraction'] = selector.active_count/selector.candidate_count
    report['methods'][method] = row
    print(backbone,method,'scope OK',flush=True)
    del wrapped,hf_model,trainable,projector,tower
    gc.collect()
Path(f'/tmp/vlm-framework-architecture-{backbone}-20261024.json').write_text(json.dumps(report,indent=2)+'\n')
