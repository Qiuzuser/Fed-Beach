"""PromptFL's Dassl constant warmup + epoch-wise cosine schedule."""
import math

from torch.optim.lr_scheduler import LRScheduler


class PromptWarmupCosineLR(LRScheduler):
    """One warmup epoch, then restart the cosine clock (WARMUP_RECOUNT)."""
    def __init__(self, optimizer, max_epochs, warmup_lr=1e-5):
        if max_epochs <= 0:
            raise ValueError('PromptFL needs a positive local-epoch budget')
        self.max_epochs = max_epochs
        self.warmup_lr = warmup_lr
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch == 0:
            return [self.warmup_lr for _ in self.base_lrs]
        cosine_epoch = self.last_epoch - 1
        return [base * (1 + math.cos(math.pi * cosine_epoch / self.max_epochs)) / 2
                for base in self.base_lrs]
