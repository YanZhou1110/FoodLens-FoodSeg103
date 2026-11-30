# FoodLens — FoodSeg103
UChicago MSADS Advanced Computer Vision Final Project.

## Setup
Clone this repository, then run `pip install -r requirements.txt`.
Dataset: https://huggingface.co/datasets/Tubisi/FoodSeg103
Original project: https://xiongweiwu.github.io/foodseg103.html

## Shared data contract
Member 1 runs eda/FoodSeg103_Member1.ipynb in Colab to produce config.json and manifest.jsonl in member1_outputs. The notebook currently mounts Google Drive; change OUT to a local project path if necessary. Both generated files are available in this repository; no separate transfer is needed. The generated files are committed in `member1_outputs/` and the executed notebook passed its shared-loader smoke test. The config pins the dataset revision; keep the same manifest across models. Seed 42; reserve official validation as test, split original training into train/val. Remove exact duplicate images before splitting. Classification IDs 1–103 map to output indices 0–102; segmentation IDs 0–103, ignore 255. ImageNet normalization; nearest-neighbor masks.

```python
from utils.food_dataset import make_loader
train = make_loader("member1_outputs", "train", size=224, batch_size=16)
val = make_loader("member1_outputs", "val", size=224, batch_size=16)
test = make_loader("member1_outputs", "test", size=224, batch_size=16)
batch = next(iter(train))
# image: B x 3 x H x W; labels: B x 103; mask: B x H x W
```

## Team
- Member 1: eda/ and utils/ — data quality, labels, splits, EDA.
- Member 2: classification/ — ResNet50 vs EfficientNet-B0, BCEWithLogitsLoss, F1 and mAP.
- Member 3: segmentation/ — U-Net vs SegFormer, CrossEntropyLoss(ignore_index=255), mIoU and Dice.
- Member 4: app/ — Streamlit inference and model operations.
- All: report/ and presentation.

Members 2 and 3 can develop models in parallel; use validation for tuning and test only for final evaluation. Do not commit raw data, credentials or large checkpoints. Record dependencies and model configurations. Member 1 EDA is executed: 7,070 unique images (4,446 train, 495 validation, 2,129 test); 48 exact duplicates removed, zero invalid records and zero metadata/mask label mismatches. Model training results are pending.
