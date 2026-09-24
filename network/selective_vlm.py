"""Selection of original Mistral blocks, with a compulsory full projector."""
import re

import torch


def block_index(name):
    match = re.fullmatch(r'model\.layers\.(\d+)\..+', name)
    return int(match.group(1)) if match else None


def is_projector(name):
    return name.startswith('model.mm_projector.')


def is_candidate(name):
    return block_index(name) is not None or is_projector(name)


def select_blocks(wrapper, selected):
    selected = tuple(sorted(selected))
    count = len(wrapper.hf_model.model.layers)
    if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < count for i in selected):
        raise ValueError('Invalid Selective Layer FT decoder block indices')
    for name, parameter in wrapper.hf_model.named_parameters():
        parameter.requires_grad_(is_projector(name) or block_index(name) in selected)
    wrapper._selected_decoder_blocks = selected


def training_mode(wrapper, selected):
    select_blocks(wrapper, selected)
    wrapper.set_prompt_training_mode()
    # Keep frozen blocks, original embeddings/final norm/head and CLIP in eval;
    # selected blocks train normally. Gradient flows through frozen later blocks.
    for idx in selected:
        wrapper.hf_model.model.layers[idx].train()
    wrapper.hf_model.model.mm_projector.train()


def candidate_state(wrapper):
    return {name: p.detach().to(device='cpu', copy=True)
            for name, p in wrapper.hf_model.named_parameters() if is_candidate(name)}


@torch.no_grad()
def load_candidate_state(wrapper, state, full=True):
    params = {n: p for n, p in wrapper.hf_model.named_parameters() if is_candidate(n)}
    expected = params if full else {n: p for n, p in params.items() if p.requires_grad}
    if (not isinstance(state, dict) or state.keys() != expected.keys()
            or any(not torch.is_tensor(state[n]) or state[n].shape != p.shape
                   for n, p in expected.items())):
        raise ValueError('Incompatible Selective Layer FT block/projector state')
    for name, p in expected.items():
        p.copy_(state[name].to(p.device))
