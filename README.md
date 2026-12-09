# FoodLens — FoodSeg103
UChicago MSADS Advanced Computer Vision Final Project.

## Setup
Clone this repository, then run `pip install -r requirements.txt`.
Dataset: https://huggingface.co/datasets/Tubisi/FoodSeg103
Original project: https://xiongweiwu.github.io/foodseg103.html

## Shared data contract
Yan Zhou runs eda/FoodSeg103_Member1.ipynb in Colab to produce config.json and manifest.jsonl in member1_outputs. The notebook currently mounts Google Drive; change OUT to a local project path if necessary. Both generated files are available in this repository; no separate transfer is needed. The generated files are committed in `member1_outputs/` and the executed notebook passed its shared-loader smoke test. The config pins the dataset revision; keep the same manifest across models. Seed 42; reserve official validation as test, split original training into train/val. Remove exact duplicate images before splitting. Classification IDs 1–103 map to output indices 0–102; segmentation IDs 0–103, ignore 255. ImageNet normalization; nearest-neighbor masks.

```python
from utils.food_dataset import make_loader
train = make_loader("member1_outputs", "train", size=224, batch_size=16)
val = make_loader("member1_outputs", "val", size=224, batch_size=16)
test = make_loader("member1_outputs", "test", size=224, batch_size=16)
batch = next(iter(train))
# image: B x 3 x H x W; labels: B x 103; mask: B x H x W
```

## Team
- Yan Zhou: eda/ and utils/ — data quality, labels, splits, EDA.
- Zimeng Yi: classification/ — ResNet50 vs EfficientNet-B0, BCEWithLogitsLoss, F1 and mAP.
- Yu Li: segmentation/ — U-Net vs SegFormer, CrossEntropyLoss(ignore_index=255), mIoU and Dice.
- Yichun Zhang: app/ — Streamlit inference and model operations.
- All: report/ and presentation.

Zimeng Yi and Yu Li can develop models in parallel; use validation for tuning and test only for final evaluation. Do not commit raw data, credentials or large checkpoints. Record dependencies and model configurations. Yan Zhou’s EDA is executed: 7,070 unique images (4,446 train, 495 validation, 2,129 test); 48 exact duplicates removed, zero invalid records and zero metadata/mask label mismatches. Classification and segmentation training code, evaluation results and figures are included in their respective directories.

## Run the application

Use Python 3.11 or 3.12 and run from this folder:

```sh
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py --server.maxUploadSize 10
```

Upload a JPEG or PNG. The first prediction downloads the released ResNet50 and SegFormer-B1 checkpoints from Google Drive and verifies their SHA-256 hashes. Internet access is required for the first download. See [app/README.md](app/README.md) for offline checkpoint locations, environment options and deployment guidance. Use the app requirements for inference; root requirements cover the data and training workflows.

## Submission contents

The source ZIP contains the tracked repository files: EDA notebook, shared data manifest and class mapping, classification and segmentation training/inference code, evaluation outputs, and the Streamlit application. It excludes raw images, model weights, local environments and Git history. The final report and presentation are maintained separately by the team and should accompany this source ZIP if required by the submission rubric.
