"""Segmentation metrics computed from one confusion matrix over a whole split.

Averaging per-batch scores would give a different, batch-size dependent number,
so pixels are accumulated first and the scores are computed once at the end.

Class averages cover only classes that occur in the split's ground truth. Eleven
ingredients never occur in validation, so validation and test mIoU average over
different classes and are not directly comparable.
"""
import torch


class SegmentationMetrics:
    def __init__(self, num_classes=104, ignore_index=255):
        self.n, self.ignore = num_classes, ignore_index
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)  # [truth, prediction]

    def update(self, prediction, target):
        """Both arguments are integer tensors of class IDs with the same shape."""
        prediction, target = prediction.detach().cpu().flatten(), target.detach().cpu().flatten()
        keep = target != self.ignore
        index = target[keep] * self.n + prediction[keep]
        self.matrix += torch.bincount(index, minlength=self.n ** 2).reshape(self.n, self.n)

    def per_class(self):
        """IoU and Dice for every class; NaN where the class has no ground-truth pixels."""
        m = self.matrix.double()
        hit, truth, predicted = m.diag(), m.sum(1), m.sum(0)
        nan = torch.full_like(hit, float('nan'))
        present = truth > 0
        iou = torch.where(present, hit / (truth + predicted - hit).clamp(min=1), nan)
        dice = torch.where(present, 2 * hit / (truth + predicted).clamp(min=1), nan)
        return {'iou': iou, 'dice': dice, 'truth_pixels': truth.long()}

    def compute(self):
        scores = self.per_class()
        iou, dice = scores['iou'], scores['dice']
        return {'miou': iou.nanmean().item(),                # includes background
                'miou_foreground': iou[1:].nanmean().item(),  # ingredients only
                'mdice': dice.nanmean().item(),
                'mdice_foreground': dice[1:].nanmean().item(),
                'pixel_accuracy': (self.matrix.diag().sum() / self.matrix.sum().clamp(min=1)).item(),
                'classes_evaluated': int((~iou.isnan()).sum())}
