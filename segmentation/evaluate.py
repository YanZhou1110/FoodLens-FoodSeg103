"""Final test-set evaluation of one trained run. Run from the repository root:

    python -m segmentation.evaluate --run unet_ce_384
    python -m segmentation.evaluate --run segformer-b1_ce_384

Writes to segmentation/results/<run>/:
    test_metrics.json   overall scores and model facts
    per_class.csv       IoU, Dice and support of every class
    per_image.csv       scores of every test image
    confusion.npy       104 x 104 pixel counts [truth, prediction]

The test split is meant to be used once per final model, so existing results are not overwritten.
Figures are made from these files by segmentation/analyze.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from segmentation.dataset import make_seg_loader
from segmentation.inference import load_names
from segmentation.metrics import SegmentationMetrics
from segmentation.models import build_model
from segmentation.train import pick_device


def image_scores(prediction, target):
    """Mean IoU over the classes in the truth or the prediction of one image, and pixel accuracy."""
    metrics = SegmentationMetrics()
    metrics.update(prediction, target)
    m = metrics.matrix.double()
    union = m.sum(0) + m.sum(1) - m.diag()
    return (m.diag()[union > 0] / union[union > 0]).mean().item(), (m.diag().sum() / m.sum()).item()


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--runs', default='segmentation/runs')
    p.add_argument('--out', default='segmentation/results')
    p.add_argument('--data', default='member1_outputs')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args(argv)
    out = Path(args.out) / args.run
    if (out / 'test_metrics.json').exists():
        raise SystemExit(f'{out} already holds test results; the test split is used once per final model.')

    checkpoint = Path(args.runs) / args.run / 'best.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    device = pick_device()
    model = build_model(saved['model_name'], pretrained=False, device=device)
    model.load_state_dict(saved['state_dict'])
    model.eval()

    loader = make_seg_loader(args.data, 'test', size=saved['size'], batch_size=args.batch_size, workers=args.workers)
    metrics, images = SegmentationMetrics(), []
    for batch in loader:
        prediction = model(batch['image'].to(device)).argmax(1).cpu()
        metrics.update(prediction, batch['mask'])
        for name, p_, t_ in zip(batch['id'], prediction, batch['mask']):
            miou, accuracy = image_scores(p_, t_)
            images.append({'id': name, 'miou': miou, 'pixel_accuracy': accuracy})

    rows = [json.loads(line) for line in (Path(args.data) / 'manifest.jsonl').read_text().splitlines()]
    support = {s: np.zeros(104, int) for s in ('train', 'test')}
    for row in rows:
        if row['split'] in support:
            support[row['split']][row['ingredient_ids']] += 1
    for s in support:  # background is in every image
        support[s][0] = sum(r['split'] == s for r in rows)
    scores, names = metrics.per_class(), load_names(Path(args.data) / 'config.json')

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'id': range(104), 'name': [names[i] for i in range(104)], 'iou': scores['iou'].numpy(),
                  'dice': scores['dice'].numpy(), 'train_images': support['train'],
                  'test_images': support['test']}).to_csv(out / 'per_class.csv', index=False)
    pd.DataFrame(images).to_csv(out / 'per_image.csv', index=False)
    np.save(out / 'confusion.npy', metrics.matrix.numpy())
    result = {'run': args.run, 'model': saved['model_name'], 'size': saved['size'], 'best_epoch': saved['epoch'],
              'images': len(images), 'test': metrics.compute(), 'validation': saved['val'],
              'parameters': sum(q.numel() for q in model.parameters()),
              'weights_mb': checkpoint.stat().st_size / 1e6}
    (out / 'test_metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
