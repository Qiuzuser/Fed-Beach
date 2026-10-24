"""SAM 分割实验的损失与评估指标。"""
import torch
import torch.nn.functional as F


def weighted_bce_loss(logits, labels, pos_weight=2.):
    """Unified supervised segmentation loss; never applied to distillation."""
    if logits.shape != labels.shape:
        raise ValueError(f'Segmentation logits/label shapes differ: {logits.shape}, {labels.shape}')
    return F.binary_cross_entropy_with_logits(
        logits.float(), labels.float(), pos_weight=logits.new_tensor(pos_weight, dtype=torch.float32),
        reduction='mean')


def segmentation_loss(logits, labels):
    """MedSAM 的训练损失：soft Dice + BCE。

    与 MedSAM 的 monai ``DiceLoss(sigmoid=True, squared_pred=True, reduction='mean')``
    + ``BCEWithLogitsLoss()`` 等价：Dice 在每张图、每个通道的空间维上计算，分母用平方和，
    平滑项均为 1e-5，再对 batch 和通道取平均。
    """
    probs = torch.sigmoid(logits)
    inter = (probs * labels).sum(dim=(-2, -1))
    denom = (probs * probs).sum(dim=(-2, -1)) + (labels * labels).sum(dim=(-2, -1))
    dice_loss = 1 - (2 * inter + 1e-5) / (denom + 1e-5)
    return dice_loss.mean() + F.binary_cross_entropy_with_logits(logits, labels)


def dice_scores(logits, labels):
    """逐图逐类的 Dice，形状 (B, C)。

    Fundus加载器提供完整OD、OC标签。此处直接评估各通道预测，
    不将预测的OC合入预测OD，也不强制预测满足包含关系。
    预测取 sigmoid > 0.5（即 logit > 0）。预测与标签都为空时记 1；G1020 有 229 张图的
    OC 标签为空，这个约定决定了这些图上的分数。
    """
    pred = logits > 0
    gt = labels > 0.5
    inter = (pred & gt).sum(dim=(-2, -1)).float()
    total = pred.sum(dim=(-2, -1)).float() + gt.sum(dim=(-2, -1)).float()
    return torch.where(total > 0, 2 * inter / total.clamp_min(1), torch.ones_like(total))


@torch.no_grad()
def evaluate(model, loader, device, class_names):
    """返回 {'dice': 各类平均, '<类名>_dice': ..., 'n': 图像数}；先对图像平均，再对类别平均。"""
    model.eval()
    scores = []
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        scores.append(dice_scores(logits, labels.to(device, non_blocking=True)).cpu())
    per_class = torch.cat(scores).mean(dim=0)
    result = {f'{name.lower()}_dice': float(value) for name, value in zip(class_names, per_class)}
    result['dice'] = float(per_class.mean())
    result['n'] = sum(len(batch) for batch in scores)
    return result
