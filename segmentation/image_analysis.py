"""Image-level analysis of the final models on the test split: python -m segmentation.image_analysis

Answers questions the pixel totals cannot: how certain is the gap between the models, how much does
region size matter, how accurate are the area shares shown in the app, and how well do the masks
identify ingredients. Nothing is tuned here. Writes segmentation/results/image_analysis.json.
"""
import json

import numpy as np
import torch

from segmentation.dataset import make_seg_loader
from segmentation.inference import ROOT
from segmentation.models import build_model
from segmentation.train import pick_device

RUNS = {'U-Net': 'unet_ce_384', 'SegFormer-B1': 'segformer-b1_ce_384'}
MIN_AREA = .005  # the default noise filter of FoodSegmenter.predict
SIZE_EDGES = [0, .02, .05, .15, 1.01]


@torch.inference_mode()
def count_pixels(run):
    """Correct, true and predicted pixels of every class in every test image: three N x 104 arrays."""
    saved = torch.load(ROOT / 'segmentation/runs' / run / 'best.pt', map_location='cpu', weights_only=True)
    device = pick_device()
    model = build_model(saved['model_name'], pretrained=False, device=device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    loader = make_seg_loader(ROOT / 'member1_outputs', 'test', size=saved['size'], batch_size=8, workers=2)
    hits, truths, predictions = [], [], []
    for batch in loader:
        for p, t in zip(model(batch['image'].to(device)).argmax(1).cpu().flatten(1), batch['mask'].flatten(1)):
            hits.append(torch.bincount(t[p == t], minlength=104))
            truths.append(torch.bincount(t, minlength=104))
            predictions.append(torch.bincount(p, minlength=104))
    return [torch.stack(x).numpy().astype(float) for x in (hits, truths, predictions)], loader.dataset.rows


def mean_iou(hit, truth, predicted):
    present = truth > 0
    return (hit[present] / (truth + predicted - hit)[present]).mean()


def f1_scores(predicted, actual):
    tp, fp, fn = (predicted & actual).sum(0), (predicted & ~actual).sum(0), (~predicted & actual).sum(0)
    precision, recall = tp.sum() / (tp.sum() + fp.sum()), tp.sum() / (tp.sum() + fn.sum())
    return {'micro_precision': precision, 'micro_recall': recall, 'micro_f1': 2 * precision * recall / (precision + recall),
            'macro_f1': (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean()}


def main():
    counts, result = {}, {}
    for model, run in RUNS.items():
        counts[model], rows = count_pixels(run)
        hit, truth, predicted = counts[model]
        pixels = truth.sum(1, keepdims=True)
        true_share, predicted_share = truth / pixels, predicted / pixels

        labels = np.zeros_like(truth, bool)  # image labels from the full-resolution masks, as used by the classifier
        for i, row in enumerate(rows):
            labels[i, row['ingredient_ids']] = True

        region, recall = true_share[:, 1:], np.divide(hit, truth, out=np.zeros_like(hit), where=truth > 0)[:, 1:]
        sizes = {}
        for low, high in zip(SIZE_EDGES, SIZE_EDGES[1:]):
            group = (region > low) & (region <= high)
            sizes[f'{low:.0%}-{min(high, 1):.0%}'] = {'regions': int(group.sum()), 'mean_pixel_recall': recall[group].mean()}

        food_error = np.abs((1 - true_share[:, 0]) - (1 - predicted_share[:, 0]))
        present = region > 0
        result[model] = {
            'miou': mean_iou(hit.sum(0), truth.sum(0), predicted.sum(0)),
            'region_size': sizes,
            'food_area_error_points': {'mean': 100 * food_error.mean(), 'median': 100 * np.median(food_error)},
            'ingredient_area_error_points': 100 * np.abs(region - predicted_share[:, 1:])[present].mean(),
            'mean_true_ingredient_share': 100 * region[present].mean(),
            'largest_ingredient_correct': (region.argmax(1) == predicted_share[:, 1:].argmax(1)).mean(),
            'ingredients_from_mask': f1_scores(predicted_share[:, 1:] >= MIN_AREA, labels[:, 1:])}

    rng, differences = np.random.default_rng(42), []
    for _ in range(2000):  # paired bootstrap: the same resampled images for both models
        sample = rng.integers(0, len(rows), len(rows))
        scores = [mean_iou(*(x[sample].sum(0) for x in counts[m])) for m in RUNS]
        differences.append(scores[1] - scores[0])
    result['miou_gain_95_interval'] = np.percentile(differences, [2.5, 97.5]).tolist()

    text = json.dumps(result, indent=2, default=lambda x: x.item())
    (ROOT / 'segmentation/results/image_analysis.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
