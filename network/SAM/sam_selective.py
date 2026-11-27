"""Select original SAM ViT-B blocks for Late FT, without adding model parameters.

The frozen prefix naturally runs without an autograd graph for ordinary image
inputs. The frozen neck must remain in the forward graph: gradients pass through
it to the selected encoder blocks. Do not wrap the whole encoder in no_grad.
"""
from network.SAM.sam_seg import freeze_unused_mask_outputs


def configure_late_ft(model, last_k=6):
    blocks = model.image_encoder.blocks
    if len(blocks) != 12:
        raise ValueError('SAM Late FT currently requires the 12-block ViT-B encoder')
    if isinstance(last_k, bool) or not isinstance(last_k, int) or not 1 <= last_k <= len(blocks):
        raise ValueError('lateft_last_k must be an integer in 1..12')

    model.requires_grad_(False)
    for block in blocks[len(blocks) - last_k:]:
        # Includes attention, MLP, block-local norms, biases and relative positions.
        block.requires_grad_(True)
    model.mask_decoder.requires_grad_(True)
    freeze_unused_mask_outputs(model)
    if getattr(model, 'output_mode', 'legacy_head') == 'legacy_head':
        model.head.requires_grad_(True)
    return model
