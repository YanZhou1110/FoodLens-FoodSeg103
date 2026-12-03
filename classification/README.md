# Member 2 — Multi-label classification

Compare ResNet50 (champion) and EfficientNet-B0 (challenger) on 103 ingredient categories, using the shared manifest and splits from `member1_outputs/`. 103 logits, sigmoid outputs, one global decision threshold tuned on validation; test used once per final model.

## Files
| File | Purpose |
|---|---|
| `train.py` | Train one model; saves `runs/<run>/{best.pt, history.csv, metrics.json, test_outputs.npz}` |
| `analyze.py` | Results table, comparison plots, per-class AP, error analysis → `figures/` |
| `predict.py` | Inference class for the app (`IngredientClassifier`) and speed benchmark |
| `figures/` | All report figures and tables (`results_table.md` = all runs) |
| `runs/*/metrics.json`, `runs/*/history.csv` | Metrics and per-epoch curves of every run |
| `train_log*.txt` | Raw training logs |

Weights (`best.pt`) are not in Git (see root README); they are shared separately.

## Reproduce
From the repo root, in an environment with `requirements.txt` installed (needs `numpy<2` with torch 2.0):
```bash
# final models
python classification/train.py --model resnet50        --aug strong --size 384 --epochs 30 --patience 100 --batch_size 64 --workers 8
python classification/train.py --model efficientnet_b0 --aug strong --size 384 --epochs 30 --patience 100 --batch_size 64 --workers 8
python classification/analyze.py --show 12
python classification/predict.py --run classification/runs/efficientnet_b0_strong_384 --benchmark
```
Each 384-px run takes about 30 minutes on one A100.

## Configuration (final models)
ImageNet-pretrained backbone, last layer replaced by a 103-unit linear layer. BCEWithLogitsLoss; AdamW (backbone lr 3e-4, head lr 3e-3, weight decay 1e-4); one-cycle schedule with 10% warm-up; batch 64; mixed precision; seed 42; 30 epochs; checkpoint with best validation macro mAP. Training augmentation (`--aug strong`): random resized crop (50–100% area, aspect 3:4–4:3), horizontal and vertical flip, rotation ±15°, color jitter (0.3, 0.3, 0.3, 0.05), random erasing (p = 0.25). Validation and test use the shared loader's resize only. Threshold grid 0.05–0.95 (step 0.05), maximizing validation micro F1.

## Results (test split, 2,129 images)
| Configuration | ResNet50 mAP / macro F1 / micro F1 | EfficientNet-B0 mAP / macro F1 / micro F1 |
|---|---|---|
| Baseline aug, 224 px | 0.400 / 0.380 / 0.586 | 0.360 / 0.305 / 0.550 |
| Strong aug, 224 px | 0.409 / 0.399 / 0.579 | 0.387 / 0.328 / 0.562 |
| Strong aug + ASL, 224 px | 0.384 / 0.368 / 0.565 | 0.370 / 0.342 / 0.565 |
| **Strong aug, 384 px (final)** | **0.433 / 0.407 / 0.606** | **0.414 / 0.390 / 0.609** |

mAP = macro average precision. Final thresholds: ResNet50 0.35, EfficientNet-B0 0.30.

| Final model | Params / weights | GPU batch 1 (A100) | GPU batch 32 | CPU batch 1 |
|---|---|---|---|---|
| ResNet50 | 23.7M / 95 MB | 5.8 ms | 472 img/s | not measured |
| EfficientNet-B0 | 4.1M / 17 MB | 8.0 ms | 778 img/s | 53 ms |

## Using the model in the app
```python
from classification.predict import IngredientClassifier
clf = IngredientClassifier("classification/runs/efficientnet_b0_strong_384")  # folder with best.pt + metrics.json
clf.predict(pil_image)
# -> [{"id": 84, "ingredient": "carrot", "confidence": 0.93, "above_threshold": True}, ...]
```
If no ingredient passes the threshold, `predict` returns the top 3 with `above_threshold: False`.
