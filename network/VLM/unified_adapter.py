"""Bottleneck Adapters after complete native CLIP/Mistral block outputs."""
from types import MethodType
import torch
from torch import nn

from network.VLM.unified import UnifiedLLaVA, _vision_forward
from util.vlm.protocol import seed_for
from util.vlm.adapter_protocol import METHODS, SUPPORTED_METHODS, WIDTH, DROPOUT


class BottleneckAdapter(nn.Module):
    def __init__(self, hidden_size, generator, bottleneck_size=WIDTH):
        super().__init__()
        self.dropout = nn.Dropout(DROPOUT)
        # Construct uninitialized CPU weights without consuming the global RNG
        # used by training dropout. Both matrices then get the specified normal.
        self.adapter_down = nn.Linear(hidden_size, bottleneck_size, bias=False,
                                      device='meta', dtype=torch.float32).to_empty(device='cpu')
        self.adapter_up = nn.Linear(bottleneck_size, hidden_size, bias=False,
                                    device='meta', dtype=torch.float32).to_empty(device='cpu')
        self.activation = nn.Tanh()
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0., std=.02, generator=generator)

    def forward(self, value):
        return self.adapter_up(self.activation(self.adapter_down(self.dropout(value))))


class AdapterAfterLinear(nn.Module):
    """Historical before-outer-residual layout, retained for explicit legacy methods."""
    def __init__(self, linear, generator):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError('Adapter insertion requires an original Mistral down_proj Linear')
        self.linear = linear.requires_grad_(False)
        self.adapter = BottleneckAdapter(linear.out_features, generator).to(device=linear.weight.device)

    def forward(self, value):
        output = self.linear(value)
        # Match upstream output_adapter's FP32 dropout input. Autocast still
        # executes the trainable linear projections in BF16; storage stays FP32.
        return output + self.adapter(output.float()).to(output.dtype)


class AdapterAfterBlock(nn.Module):
    """Adapt only the hidden output; preserve attention/cache tuple entries."""
    def __init__(self, block, adapter):
        super().__init__()
        self.block = block.requires_grad_(False)
        self.adapter = adapter.to(device=next(block.parameters()).device)

    def delta(self, hidden):
        return self.adapter(hidden.float())

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if not isinstance(outputs, tuple) or not outputs or not torch.is_tensor(outputs[0]):
            raise TypeError('Native Transformer block must return a hidden-state tuple')
        hidden = outputs[0]
        return (hidden+self.delta(hidden).to(hidden.dtype), *outputs[1:])


def effective_visual_blocks(tower):
    layers = tower.vision_tower.vision_model.encoder.layers
    selected = int(tower.select_layer)
    count = selected if selected>=0 else len(layers)+1+selected
    if not 1<=count<=len(layers):
        raise ValueError('Visual Adapter needs features from at least one CLIP block')
    return layers,count


def add_visual_block_adapters(tower, seed):
    layers,count = effective_visual_blocks(tower)
    for layer in layers[:count]:
        if isinstance(layer,AdapterAfterBlock) or not isinstance(layer.mlp.fc2,nn.Linear):
            raise TypeError('Expected original CLIP blocks; Adapter injection cannot be repeated')
    generator = torch.Generator().manual_seed(seed_for(seed,'vlm_visual_block_bottleneck_adapter'))
    layout = []
    for index in range(count):
        block = layers[index]
        hidden = block.mlp.fc2.out_features
        layers[index] = AdapterAfterBlock(block,BottleneckAdapter(hidden,generator))
        layout.append({'kind':'shared_visual_adapter','target':f'vision_model.encoder.layers.{index}',
            'placement':'after_complete_block_FFN_outer_residual','hidden_size':hidden,
            'bottleneck_size':WIDTH,'bias':False,'activation':'Tanh','scale':1.,'dropout':DROPOUT})
    tower.forward = MethodType(_vision_forward,tower)
    return layout


def apply_adapter_scope(model, method, seed, expected_layers=32):
    if method not in SUPPORTED_METHODS:
        raise ValueError(f'Unsupported VLM Adapter method: {method}')
    layers = model.model.layers
    if len(layers) != expected_layers:
        raise ValueError('Unexpected Mistral decoder layer count')
    projector = model.model.mm_projector
    hidden = model.config.hidden_size
    visual = getattr(model.config, 'mm_hidden_size', 1024)
    if (not isinstance(projector, nn.Sequential) or len(projector)!=3
            or not isinstance(projector[0], nn.Linear) or not isinstance(projector[1], nn.GELU)
            or not isinstance(projector[2], nn.Linear)
            or (projector[0].in_features,projector[0].out_features)!=(visual,hidden)
            or (projector[2].in_features,projector[2].out_features)!=(hidden,hidden)
            or projector[0].bias is None or projector[2].bias is None):
        raise ValueError('Expected complete pretrained Linear-GELU-Linear Projector with both biases')
    if expected_layers==32 and (hidden,visual)!=(4096,1024):
        raise ValueError('Formal Adapter architecture requires Mistral-7B and CLIP ViT-L/14')
    # Validate the language layout before changing any module.
    for layer in layers:
        if isinstance(layer,AdapterAfterBlock) or not isinstance(layer.mlp.down_proj, nn.Linear):
            raise TypeError('Expected original down_proj; Adapter injection cannot be repeated')
        if layer.mlp.down_proj.out_features != model.config.hidden_size:
            raise ValueError('Mistral down_proj must output the decoder hidden dimension')
    reference = sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    generator = torch.Generator(device='cpu').manual_seed(seed_for(seed, 'vlm_output_bottleneck_adapter'))
    layout = []
    for index, layer in enumerate(layers):
        original = layer.mlp.down_proj
        if method in METHODS:
            layers[index] = AdapterAfterBlock(layer,BottleneckAdapter(hidden,generator))
        else:
            layer.mlp.down_proj = AdapterAfterLinear(original,generator)
        layout.append({'target':f'model.layers.{index}' if method in METHODS else f'model.layers.{index}.mlp.down_proj',
                       'placement':'after_complete_block_FFN_outer_residual' if method in METHODS else 'after_original_projection_before_outer_residual',
                       'hidden_size':original.out_features, 'bottleneck_size':WIDTH,
                       'bias':False, 'activation':'Tanh', 'scale':1., 'dropout':DROPOUT})
    if method in METHODS:
        tower = model.get_vision_tower()
        visual_layout = add_visual_block_adapters(tower,seed)
        if expected_layers==32 and (len(visual_layout)!=23 or tower.config.hidden_size!=1024):
            raise ValueError('Formal Adapter uses the 23 effective CLIP ViT-L/14 blocks')
        layout.extend(visual_layout)
    model.model.mm_projector.requires_grad_(True)
    for parameter in model.parameters():
        parameter.data = parameter.data.to(dtype=torch.float32 if parameter.requires_grad else torch.bfloat16)
    return reference, layout


class AdapterLLaVA(UnifiedLLaVA):
    layout_kind = 'adapter_targets'

    def __init__(self, args, native_model=None, tokenizer=None, processor=None):
        super().__init__(args, native_model, tokenizer, processor, scope_factory=apply_adapter_scope)

    def train_mode(self):
        super().train_mode()
        # The base intentionally keeps the frozen backbone in eval mode. Enable
        # only new Adapter dropout; native checkpoint recomputation preserves RNG.
        for module in self.hf_model.modules():
            if isinstance(module, BottleneckAdapter):
                module.train()
