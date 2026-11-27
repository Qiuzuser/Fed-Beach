"""零提示的 SAM ViT-B 分割模型，SAM benchmark 的所有方法共用。

- 主干：SAM ViT-B / 原版 MedSAM（network/SAM/segment_anything），加载对应权重。
  加载器输入为 [0,1] 的 RGB，模型内按协议执行一次标准化：新 Nuclei 默认 SAM 官方
  mean/std 或 MedSAM 逐图 min-max；历史 Fundus 的 unit 模式保持 [0,1]。
- 提示：训练、验证和测试都不给任何点、框或掩码，prompt encoder 的三个输入都为 None。
  此时稀疏提示序列为空，稠密提示是预训练的 no_mask_embed（不替换成全零），位置编码保持原样。
  整个 prompt encoder 冻结，包括 no_mask_embed、not_a_point_embed 和点类型嵌入。
  官方实现在三个输入都为 None 时按 batch=1 返回，这里把两种提示显式扩展到实际 batch；
  MedSAM 版 mask decoder 在图像与提示的 batch 相同时逐图对应，不会重复图像。
- 统一协议直接使用原生第 0 张 256×256 掩码 logits，不新增任务头。
- IoU 预测头和仅负责第 1..3 张掩码的原始 hypernetwork MLP 不参与基础分割损失，冻结。
  原有全部 mask tokens 仍保留在 Transformer 中。legacy 模式单独保留历史融合头。
"""
import torch
import torch.nn as nn

from network.SAM.segment_anything import sam_model_registry


class SAMInputNormalization(nn.Module):
    """Input is float32 RGB /255. Apply the selected backbone convention once."""

    def __init__(self, mode='unit'):
        super().__init__()
        if mode not in ('unit', 'sam', 'medsam'):
            raise ValueError(f'Unknown SAM normalization: {mode}')
        self.mode = mode
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1) / 255,
                             persistent=False)
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1) / 255,
                             persistent=False)

    def forward(self, images):
        if self.mode == 'sam':
            return (images - self.mean) / self.std
        if self.mode == 'medsam':
            low = images.amin(dim=(1, 2, 3), keepdim=True)
            high = images.amax(dim=(1, 2, 3), keepdim=True)
            return (images - low) / (high - low).clamp_min(1e-8)
        return images  # Historical Fundus convention.


def select_segmentation_output(model, masks):
    """Select the native single-mask token; legacy models retain their old head."""
    if getattr(model, 'output_mode', 'legacy_head') == 'mask0':
        return masks[:, :1]
    return model.head(masks)


def freeze_unused_mask_outputs(model):
    """Keep unused prediction MLPs outside optimizers and communication."""
    decoder = model.mask_decoder
    decoder.iou_prediction_head.requires_grad_(False)
    if getattr(model, 'output_mode', 'legacy_head') == 'mask0':
        for mlp in decoder.output_hypernetworks_mlps[1:]:
            mlp.requires_grad_(False)


class SAMSegmenter(nn.Module):
    def __init__(self, checkpoint, num_classes=1, model_type='vit_b', input_normalization='unit',
                 output_mode='mask0'):
        super().__init__()
        if output_mode not in ('mask0', 'legacy_head'):
            raise ValueError('Unknown SAM output mode')
        if output_mode == 'mask0' and num_classes != 1:
            raise ValueError('Native mask0 output requires binary single-channel segmentation')
        self.output_mode = output_mode
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.input_normalizer = SAMInputNormalization(input_normalization)
        if output_mode == 'legacy_head':
            self.head = nn.Conv2d(self.mask_decoder.num_mask_tokens, num_classes, kernel_size=1)
        # 原版完整 SAM 的参数量（不含 head），作为 Params 百分比的分母
        self.reference_params = sum(p.numel() for p in sam.parameters())
        for module in (self.prompt_encoder, self.mask_decoder.iou_prediction_head):
            for param in module.parameters():
                param.requires_grad_(False)
        freeze_unused_mask_outputs(self)

    def forward(self, images):
        images = self.input_normalizer(images)
        batch = images.shape[0]
        # 稀疏提示 (1, 0, 256)，稠密提示 (1, 256, 64, 64)；prompt encoder 冻结，不需要梯度
        sparse, dense = self.prompt_encoder(points=None, boxes=None, masks=None)
        masks, _ = self.mask_decoder.predict_masks(
            image_embeddings=self.image_encoder(images),
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse.expand(batch, -1, -1),
            dense_prompt_embeddings=dense.expand(batch, -1, -1, -1),
        )
        return select_segmentation_output(self, masks)


def build_sam_segmenter(args):
    return SAMSegmenter(args.sam_checkpoint, num_classes=args.num_classes,
                        input_normalization=getattr(args, 'input_normalization', 'unit'),
                        output_mode='mask0' if getattr(args, 'recipe', 'unified') == 'unified' else 'legacy_head')
