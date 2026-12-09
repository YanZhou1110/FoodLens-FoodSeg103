# Member 3 — Semantic segmentation

Compares U-Net (ResNet34 encoder) with SegFormer-B1. Both start from ImageNet encoder weights and use the same split, input size (384 px), augmentation and loss. There are 104 output classes including background; mask value 255 is ignored.

| File | Purpose |
|---|---|
| `dataset.py` | Member 1's shared dataset plus paired crop, flips and color jitter for training |
| `models.py` | U-Net and SegFormer (`unet`, `segformer-b0`, `-b1`, `-b2`) |
| `losses.py` | Cross-entropy (`ce`) and cross-entropy + Dice (`ce_dice`) |
| `metrics.py` | mIoU, Dice, pixel accuracy and per-class scores |
| `train.py` | Training, validation, checkpoints, loss curves |
| `inference.py` | `FoodSegmenter`: one photo in, mask, overlay and area shares out |
| `evaluate.py` | Final test-set evaluation of one run |
| `analyze.py` | Figures and error analysis from the saved results |
| `image_analysis.py` | Confidence interval, region size, area-share error and ingredients found from masks |
| `benchmark.py` | Inference time per photo |
| `test_segmentation.py` | Fast checks on synthetic data (needs `pytest`) |

## Run
From the repository root. The first run downloads the dataset and the ImageNet weights.

```bash
pip install -r requirements.txt
python -m pytest segmentation -q
python -m segmentation.train --model unet
python -m segmentation.train --model segformer-b1
```

If a run is interrupted, repeat the same command with `--resume`. Results go to `segmentation/runs/<name>/`: `best.pt`, `last.pt`, `history.csv`, `curves.png`, `config.json`. Checkpoints (`*.pt`) are ignored by git. See `python -m segmentation.train --help` for all options.

## Metric definitions
- Pixels are accumulated over the whole split before scores are computed; scores are not averaged per batch or image.
- `miou` and `mdice` include background. The `_foreground` versions cover ingredients only.
- Class averages include only classes present in the split's ground truth. Eleven ingredients are absent from validation, so validation and test mIoU are not directly comparable.
- Scores are computed at the model's input resolution.
- `best.pt` is chosen by validation `miou`. The test split is used only for the final evaluation.

## Results
Both models: 384 px, batch size 8, 40 epochs, cross-entropy, seed 42. SegFormer-B1 was selected on validation; each model was then evaluated once on the test split (2,129 images, all 104 classes).

| | U-Net | SegFormer-B1 |
|---|---|---|
| Validation mIoU (93 classes present) | 0.283 | **0.381** |
| Test mIoU | 0.248 | **0.336** |
| Test mIoU, ingredients only | 0.241 | **0.331** |
| Test Dice | 0.346 | **0.458** |
| Test pixel accuracy | 0.749 | **0.777** |
| Parameters / weight file | 24.5M / 98 MB | **13.7M / 55 MB** |
| Time per photo, Apple M5 GPU / CPU | 29 / **153 ms** | **26** / 193 ms |

Time is the median of the full `predict` call on a 512 x 384 photo. Details are in `results/`: `test_metrics.json`, `per_class.csv` and `per_image.csv` per run, plus `analysis.json`, `image_analysis.json`, `confused_pairs.csv`, `latency.csv` and `figures/`.

To reproduce after training:

```bash
python -m segmentation.evaluate --run unet_ce_384
python -m segmentation.evaluate --run segformer-b1_ce_384
python -m segmentation.benchmark
python -m segmentation.analyze
python -m segmentation.image_analysis
```

## Using the model in the app (Member 4)
Needed files: `segmentation/models.py`, `segmentation/inference.py`, `segmentation/runs/segformer-b1_ce_384/best.pt`, `member1_outputs/config.json`. Weights are ignored by git, so `best.pt` is shared separately. The dataset is not needed. Packages: `torch`, `torchvision`, `transformers`, `numpy`, `Pillow`.

```python
import streamlit as st
from PIL import Image
from segmentation.inference import FoodSegmenter

@st.cache_resource
def load_segmenter():
    return FoodSegmenter()

upload = st.file_uploader('Food photo', type=['jpg', 'jpeg', 'png'])
if upload:
    result = load_segmenter().predict(Image.open(upload))
    st.image(result['overlay'])
    st.dataframe(result['ingredients'])
```

Run `streamlit run` with the repository root on the Python path, for example `PYTHONPATH=. streamlit run app/app.py`.

Each item in `result['ingredients']` has `id`, `name`, `area_of_image`, `area_of_food`, `confidence` (all 0 to 1) and `color` (hex, as in the overlay). `result['mask']` holds class IDs at the size of the photo.

- `id` is the segmentation ID (1 to 103). The classifier's output index is `id - 1`.
- `confidence` is the mean softmax probability over the region. It is not a calibrated probability that the ingredient is present and is not comparable with the classifier's sigmoid scores.
- Ingredients covering less than 0.5% of the photo are dropped as noise; change this with `predict(image, min_area=...)`. The test scores above use the raw output.
- Area shares are shares of pixels, not weight or calories.
