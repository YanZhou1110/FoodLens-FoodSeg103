"""Inference time per photo for both final models: python -m segmentation.benchmark

Times the full FoodSegmenter.predict call (resize, model, mask, overlay) on a 512 x 384
photo, the median size in the dataset, one photo at a time. Writes results/latency.csv.
"""
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from segmentation.inference import ROOT, FoodSegmenter

RUNS = ['unet_ce_384', 'segformer-b1_ce_384']


def main(repeats=50, warmup=10):
    noise = np.random.default_rng(0).integers(0, 256, (24, 32, 3), np.uint8)
    photo = Image.fromarray(noise).resize((512, 384), Image.Resampling.BICUBIC)
    devices = ['cpu'] + [d for d, ok in (('mps', torch.backends.mps.is_available()), ('cuda', torch.cuda.is_available())) if ok]
    rows = []
    for run in RUNS:
        for device in devices:
            segmenter = FoodSegmenter(ROOT / 'segmentation/runs' / run / 'best.pt', device=device)
            times = []
            for _ in range(warmup + repeats):
                start = time.perf_counter()
                segmenter.predict(photo)  # ends with results on the CPU, so GPU work is included
                times.append(1000 * (time.perf_counter() - start))
            times = times[warmup:]
            rows.append({'run': run, 'device': device, 'median_ms': np.median(times), 'p95_ms': np.percentile(times, 95)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(ROOT / 'segmentation/results/latency.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
