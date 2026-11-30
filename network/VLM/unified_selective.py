"""Original-parameter scopes for fixed Last2, historical Layer FT and SPIDER."""
import torch

from network.VLM.fedspu import BLOCK_NAMES,visual_block_info,enable_visual_blocks
from network.VLM.unified import UnifiedLLaVA, validate_projector


def block_index(name):
    prefix='hf_model.model.layers.'
    return int(name[len(prefix):].split('.')[0]) if name.startswith(prefix) else None


def visual_block_index(name):
    marker='.vision_model.encoder.layers.'
    return int(name.split(marker,1)[1].split('.')[0]) if marker in name else None


def apply_selective_scope(model,method,seed,expected_layers=32):
    if method not in ('fedavglast2_vlm','selectivelayer_vlm','spider_vlm') or len(model.model.layers)!=expected_layers:
        raise ValueError('Selective requires the expected complete Mistral decoder')
    if expected_layers<2:raise ValueError('Selective requires at least two decoder blocks')
    validate_projector(model)
    if expected_layers==32 and (model.config.hidden_size,model.config.mm_hidden_size)!=(4096,1024):
        raise ValueError('Formal Selective requires Mistral-7B and CLIP ViT-L/14')
    for block in model.model.layers:
        if set(dict(block.named_parameters()))!=set(BLOCK_NAMES):
            raise ValueError('Unexpected original Mistral block parameters')
    if method!='selectivelayer_vlm':
        _,_,visual_count,_=visual_block_info(model,expected_layers)
    reference=sum(p.numel() for p in model.parameters())
    candidates=range(expected_layers) if method=='selectivelayer_vlm' else range(expected_layers-2,expected_layers)
    model.requires_grad_(False)
    for i in candidates:model.model.layers[i].requires_grad_(True)
    visual_layout=[]
    if method!='selectivelayer_vlm':
        visual_layout=enable_visual_blocks(model,range(max(0,visual_count-2),visual_count),expected_layers)
    model.model.mm_projector.requires_grad_(True)
    # Dynamic Layer FT retains all original candidate masters in FP32 even
    # while a particular round freezes most of them. Never round their history.
    for p in model.parameters():p.data=p.data.to(torch.float32 if p.requires_grad else torch.bfloat16)
    return reference,[{'block':i,'parameters':[f'model.layers.{i}.{n}' for n in BLOCK_NAMES]} for i in candidates]+visual_layout


class SelectiveLLaVA(UnifiedLLaVA):
    layout_kind='original_visual_and_decoder_candidates'

    def __init__(self,args,native_model=None,tokenizer=None,processor=None):
        super().__init__(args,native_model,tokenizer,processor,scope_factory=apply_selective_scope)
