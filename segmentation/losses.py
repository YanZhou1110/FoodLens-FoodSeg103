"""Cross-entropy, optionally combined with soft Dice loss."""
import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits, target, ignore_index=255, eps=1.):
    """1 - mean soft Dice over the foreground and background classes present in the batch.

    Every present class counts equally, so small and rare ingredients matter more
    than they do in cross-entropy. Avoids a one-hot target, which is large for 104 classes.
    """
    classes = logits.shape[1]
    probs = logits.float().softmax(1).permute(0, 2, 3, 1).reshape(-1, classes)
    target = target.reshape(-1)
    valid = target != ignore_index
    safe = target.masked_fill(~valid, 0)
    weight = valid.to(probs.dtype)

    true_prob = probs.gather(1, safe[:, None]).squeeze(1) * weight
    zeros = probs.new_zeros(classes)
    overlap = zeros.index_add(0, safe, true_prob)
    truth = zeros.index_add(0, safe, weight)
    predicted = weight @ probs
    dice = (2 * overlap + eps) / (truth + predicted + eps)
    present = (truth > 0).to(probs.dtype)
    return 1 - (dice * present).sum() / present.sum().clamp(min=1)


class SegmentationLoss(nn.Module):
    def __init__(self, kind='ce', ignore_index=255):
        super().__init__()
        if kind not in ('ce', 'ce_dice'):
            raise ValueError(f'Unknown loss: {kind}')
        self.kind, self.ignore = kind, ignore_index

    def forward(self, logits, target):
        loss = F.cross_entropy(logits.float(), target, ignore_index=self.ignore)
        if self.kind == 'ce_dice':
            loss = loss + soft_dice_loss(logits, target, self.ignore)
        return loss
