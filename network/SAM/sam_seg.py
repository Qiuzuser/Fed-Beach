"""零提示的 SAM ViT-B 分割模型，SAM benchmark 的所有方法共用。

- 主干：SAM ViT-B / 原版 MedSAM（network/SAM/segment_anything），加载对应权重。
  加载器输入为 [0,1] 的 RGB，模型内按协议执行一次标准化：新 Nuclei 默认 SAM 官方
  mean/std 或 MedSAM 逐图 min-max；历史 Fundus 的 unit 模式保持 [0,1]。
- 提示：训练、验证和测试都不给任何点、框或掩码，prompt encoder 的三个输入都为 None。
  此时稀疏提示序列为空，稠密提示是预训练的 no_mask_embed（不替换成全零），位置编码保持原样。
  整个 prompt encoder 冻结，包括 no_mask_embed、not_a_point_embed 和点类型嵌入。
  官方实现在三个输入都为 None 时按 batch=1 返回，这里把两种提示显式扩展到实际 batch；
  MedSAM 版 mask decoder 在图像与提示的 batch 相同时逐图对应，不会重复图像。
- 输出：mask decoder 中 4 个 mask token 的 256×256 低分辨率掩码，经 1×1 卷积 ``head``
  映射为 num_classes 个通道的 logits。这个输出头不属于原版 SAM，与 综述/ FedSA 实验的
  两类输出头（FedOurs 的 seg1）相同；Params 百分比的分母不含它。
- IoU 预测头的输出不参与损失，拿不到梯度，统一冻结，不计入可训练参数和通信量。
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


class SAMSegmenter(nn.Module):
    def __init__(self, checkpoint, num_classes=2, model_type='vit_b', input_normalization='unit'):
        super().__init__()
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.input_normalizer = SAMInputNormalization(input_normalization)
        self.head = nn.Conv2d(self.mask_decoder.num_mask_tokens, num_classes, kernel_size=1)
        # 原版完整 SAM 的参数量（不含 head），作为 Params 百分比的分母
        self.reference_params = sum(p.numel() for p in sam.parameters())
        for module in (self.prompt_encoder, self.mask_decoder.iou_prediction_head):
            for param in module.parameters():
                param.requires_grad_(False)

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
        return self.head(masks)


def build_sam_segmenter(args):
    return SAMSegmenter(args.sam_checkpoint, num_classes=args.num_classes,
                        input_normalization=getattr(args, 'input_normalization', 'unit'))
