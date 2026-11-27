"""Fixed original encoder/decoder blocks plus the pretrained SAM neck."""

SCOPE_VERSION = 'sam_fedlastk_encoder6_decoder2_neck_v1'
ENCODER_LAST_K = 6
DECODER_LAST_K = 2


def configure_fedlastk(model, encoder_last_k=ENCODER_LAST_K, decoder_last_k=DECODER_LAST_K):
    """Keep the full mask0 graph and train only the selected blocks and connector.

    The connector is image_encoder.neck (768 -> 256 in ViT-B). Decoder output
    tokens, final attention/norm, upscaling and hypernetworks stay pretrained.
    Frozen output modules still propagate gradients to the selected blocks.
    """
    encoder = model.image_encoder.blocks
    decoder = model.mask_decoder.transformer.layers
    if len(encoder) != 12 or len(decoder) != 2:
        raise ValueError('FedLastK requires the 12-block encoder and 2-block decoder of SAM ViT-B')
    if (type(encoder_last_k) is not int or type(decoder_last_k) is not int
            or not 1 <= encoder_last_k <= len(encoder) or not 1 <= decoder_last_k <= len(decoder)):
        raise ValueError('FedLastK block counts must be integers within the encoder/decoder depths')
    if getattr(model, 'output_mode', None) != 'mask0' or hasattr(model, 'head'):
        raise ValueError('FedLastK uses native mask0 without an added task head')
    if not any(True for _ in model.image_encoder.neck.parameters()):
        raise ValueError('FedLastK requires the pretrained image_encoder.neck connector')

    model.requires_grad_(False)
    for block in encoder[-encoder_last_k:]:
        # Includes Attention, MLP, norms, biases and relative position parameters.
        block.requires_grad_(True)
    for block in decoder[-decoder_last_k:]:
        block.requires_grad_(True)
    model.image_encoder.neck.requires_grad_(True)
    return model
