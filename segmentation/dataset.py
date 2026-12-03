"""Segmentation data loading: Member 1's shared dataset plus stronger paired augmentation.

The split, class IDs, normalization and val/test preprocessing all come from
utils/food_dataset.py. Only the training augmentation differs.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from utils.food_dataset import FoodDataset

MEAN, STD = [.485, .456, .406], [.229, .224, .225]


class SegmentationDataset(FoodDataset):
    """Returns {'image': 3xHxW float, 'mask': HxW int64, 'id': str}."""

    def __init__(self, folder, split, size=384, augment=False):
        super().__init__(folder, split, size, augment)
        self.jitter = T.ColorJitter(brightness=.3, contrast=.3, saturation=.3, hue=.05)

    def __getitem__(self, i):
        if not self.augment:
            item = super().__getitem__(i)
            return {k: item[k] for k in ('image', 'mask', 'id')}
        row = self.rows[i]
        example = self.raw[row['source']][row['index']]
        image, mask = example['image'].convert('RGB'), example['label']

        # Geometry is applied identically to both; the mask always uses nearest-neighbor.
        box = T.RandomResizedCrop.get_params(image, scale=(.5, 1.), ratio=(3 / 4, 4 / 3))
        size = [self.size, self.size]
        image = F.resized_crop(image, *box, size, InterpolationMode.BILINEAR, antialias=True)
        mask = F.resized_crop(mask, *box, size, InterpolationMode.NEAREST)
        if torch.rand(1).item() < .5:
            image, mask = F.hflip(image), F.hflip(mask)
        if torch.rand(1).item() < .5:  # most photos are taken from above
            image, mask = F.vflip(image), F.vflip(mask)

        image = self.jitter(image)  # color changes never touch the mask
        return {'image': F.normalize(F.to_tensor(image), MEAN, STD),
                'mask': torch.from_numpy(np.array(mask, dtype=np.int64)),
                'id': f"{row['source']}:{row['index']}"}


def make_seg_loader(folder, split, size=384, batch_size=8, workers=2, seed=42,
                    augment=True, limit=None):
    """Loader for 'train', 'val' or 'test'. `limit` keeps only the first N images."""
    data = SegmentationDataset(folder, split, size, augment=augment)
    if limit:
        data = Subset(data, range(min(limit, len(data))))
    training = split == 'train'
    return DataLoader(data, batch_size=batch_size, shuffle=training,
                      drop_last=training and len(data) > batch_size,
                      num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))
