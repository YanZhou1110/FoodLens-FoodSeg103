"""Figures and error analysis from the saved test results: python -m segmentation.analyze

Reads segmentation/runs and segmentation/results. Writes segmentation/results/figures/*.png,
confused_pairs.csv and analysis.json. Example images are picked by fixed rules, not by hand.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from segmentation.dataset import SegmentationDataset
from segmentation.inference import PALETTE, ROOT, FoodSegmenter, draw_overlay, load_names

RUNS = {'U-Net': 'unet_ce_384', 'SegFormer-B1': 'segformer-b1_ce_384'}
COLORS = {'U-Net': '#f47230', 'SegFormer-B1': '#257de0'}
BEST = 'SegFormer-B1'  # chosen on validation
RESULTS = ROOT / 'segmentation/results'
FIGURES = RESULTS / 'figures'
MIN_TEST_IMAGES = 5  # classes with fewer test images are too noisy to rank
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'axes.titlesize': 11, 'axes.axisbelow': True})


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def plot_comparison(tests):
    keys = {'miou': 'mIoU', 'mdice': 'Dice', 'pixel_accuracy': 'Pixel accuracy'}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for j, model in enumerate(RUNS):
        bars = ax.bar(np.arange(3) + (j - .5) * .36, [tests[model]['test'][k] for k in keys], .33, color=COLORS[model], label=model)
        ax.bar_label(bars, fmt='%.3f', padding=2)
    ax.set(xticks=range(3), xticklabels=keys.values(), ylim=(0, 1), ylabel='Score', title='Test set (2,129 images)')
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, loc='upper left')
    save(fig, 'test_comparison')


def plot_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    for model, run in RUNS.items():
        h = pd.read_csv(ROOT / 'segmentation/runs' / run / 'history.csv')
        axes[0].plot(h.epoch, h.miou, color=COLORS[model], lw=2, label=model)
        axes[1].plot(h.epoch, h.val_loss, color=COLORS[model], lw=2, label=f'{model}, validation')
        axes[1].plot(h.epoch, h.train_loss, color=COLORS[model], lw=1.5, ls=':', label=f'{model}, training')
    axes[0].set(xlabel='Epoch', ylabel='mIoU', title='Validation mIoU', ylim=(0, None))
    axes[1].set(xlabel='Epoch', ylabel='Cross-entropy', title='Training and validation loss', ylim=(0, None))
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, 'training_curves')


def plot_classes(classes):
    ranked = classes[(classes.id > 0) & (classes.test_images >= MIN_TEST_IMAGES)].sort_values(f'iou_{BEST}', ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True)
    for ax, part, title in ((axes[0], ranked.head(15), '15 highest'), (axes[1], ranked.tail(15), '15 lowest')):
        y = np.arange(len(part))[::-1]
        ax.hlines(y, part[['iou_U-Net', f'iou_{BEST}']].min(axis=1), part[['iou_U-Net', f'iou_{BEST}']].max(axis=1), color='#cccccc', lw=2)
        for model in RUNS:
            ax.scatter(part[f'iou_{model}'], y, s=55, color=COLORS[model], edgecolor='white', label=model, zorder=3)
        ax.set(yticks=y, yticklabels=[f'{r.name_} ({r.train_images})' for r in part.itertuples()], xlabel='Test IoU',
               xlim=(-.03, 1), title=f'{title} (training images)')
        ax.grid(axis='x', alpha=.25)
    axes[1].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    save(fig, 'per_class_iou')


def plot_frequency(classes):
    food = classes[classes.id > 0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, model in zip(axes, RUNS):
        ax.scatter(food.train_images, food[f'iou_{model}'], s=36, color=COLORS[model], edgecolor='white', alpha=.85)
        ax.set(xscale='log', xlabel='Training images (log scale)',
               title=f"{model} (Spearman ρ = {food.train_images.corr(food[f'iou_{model}'], method='spearman'):.2f})", ylim=(-.03, 1))
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Test IoU')
    fig.tight_layout()
    save(fig, 'iou_vs_frequency')


def confused_pairs(matrix, names):
    """Ingredient pairs with the most pixels labeled A but predicted B, both being food."""
    food = matrix[1:, 1:].astype(float)
    truth = matrix.sum(1)[1:]
    np.fill_diagonal(food, 0)
    rows = [{'truth': names[a + 1], 'predicted': names[b + 1], 'pixels': int(food[a, b]),
             'share_of_truth_pixels': food[a, b] / truth[a]}
            for a, b in zip(*np.unravel_index(np.argsort(-food, axis=None)[:15], food.shape))]
    return pd.DataFrame(rows)


def plot_pairs(pairs):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(pairs))[::-1]
    bars = ax.barh(y, pairs.pixels / 1e6, .7, color=COLORS[BEST])
    ax.bar_label(bars, [f'{s:.0%} of {t}' for s, t in zip(pairs.share_of_truth_pixels, pairs.truth)], padding=3, fontsize=8)
    ax.set(yticks=y, yticklabels=[f'{p.truth} → {p.predicted}' for p in pairs.itertuples()],
           xlabel='Million test pixels', title=f'Most confused ingredients, {BEST} (true → predicted)')
    ax.margins(x=.2)
    ax.grid(axis='x', alpha=.25)
    save(fig, 'confused_pairs')


def plot_examples(dataset, segmenters, picks, names, filename):
    """One row per image: photo, ground truth, U-Net, SegFormer, and a color key (* = not in the ground truth)."""
    index = {f"{r['source']}:{r['index']}": i for i, r in enumerate(dataset.rows)}
    fig, axes = plt.subplots(len(picks), 5, figsize=(11.5, 2.05 * len(picks)), width_ratios=[1, 1, 1, 1, .95], squeeze=False)
    for row, (name, title) in zip(axes, picks):
        r = dataset.rows[index[name]]
        example = dataset.raw[r['source']][r['index']]
        photo, truth = example['image'].convert('RGB'), np.array(example['label'])
        masks = [truth] + [s.predict(photo, min_area=0)['mask'] for s in segmenters.values()]
        row[0].imshow(photo)
        row[0].set_title(title, fontsize=9.5)
        for ax, mask in zip(row[1:4], masks):
            ax.imshow(draw_overlay(photo, mask))
        shares = [np.bincount(m.ravel(), minlength=256) / m.size for m in masks]
        shown = [i for i in np.argsort(-np.max(shares, 0)) if i and (shares[0][i] > 0 or max(s[i] for s in shares) > .02)][:7]
        row[4].legend(handles=[Patch(color=PALETTE[i] / 255, label=names[i] + ('' if shares[0][i] else ' *')) for i in shown],
                      loc='center left', frameon=False, fontsize=9.5, borderaxespad=0, handlelength=1.2, labelspacing=.35)
        for ax in row:
            ax.axis('off')
    for ax, title in zip(axes[0, 1:4], ['Ground truth', *segmenters]):
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    save(fig, filename)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = load_names()
    tests = {m: json.loads((RESULTS / r / 'test_metrics.json').read_text()) for m, r in RUNS.items()}
    tables = {m: pd.read_csv(RESULTS / r / 'per_class.csv') for m, r in RUNS.items()}
    images = {m: pd.read_csv(RESULTS / r / 'per_image.csv') for m, r in RUNS.items()}
    matrices = {m: np.load(RESULTS / r / 'confusion.npy') for m, r in RUNS.items()}
    classes = tables[BEST][['id', 'name', 'train_images', 'test_images']].rename(columns={'name': 'name_'})
    for m in RUNS:
        classes[f'iou_{m}'] = tables[m].iou
    food = classes[classes.id > 0]

    plot_comparison(tests)
    plot_curves()
    plot_classes(classes)
    plot_frequency(classes)
    pairs = confused_pairs(matrices[BEST], names)
    pairs.to_csv(RESULTS / 'confused_pairs.csv', index=False)
    plot_pairs(pairs)

    groups = pd.cut(food.train_images, [0, 9, 24, 99, 299, 10 ** 6], labels=['1-9', '10-24', '25-99', '100-299', '300+'])
    analysis = {'mean_iou_by_training_images': {}, 'spearman_iou_vs_training_images': {}, 'ingredients_with_iou_below_0.01': {},
                'pixel_errors': {}, 'ingredients_where_best_beats_other': int((food[f'iou_{BEST}'] > food['iou_U-Net']).sum()),
                'images_where_best_beats_other': float((images[BEST].miou > images['U-Net'].miou).mean()),
                'classes_per_group': groups.value_counts(sort=False).to_dict()}
    for m, c in matrices.items():
        analysis['mean_iou_by_training_images'][m] = food.groupby(groups, observed=True)[f'iou_{m}'].mean().round(3).to_dict()
        analysis['spearman_iou_vs_training_images'][m] = round(food.train_images.corr(food[f'iou_{m}'], method='spearman'), 3)
        analysis['ingredients_with_iou_below_0.01'][m] = int((food[f'iou_{m}'] < .01).sum())
        wrong = c.sum() - np.trace(c)
        analysis['pixel_errors'][m] = {'food_predicted_as_background': float(c[1:, 0].sum() / wrong),
                                       'background_predicted_as_food': float(c[0, 1:].sum() / wrong),
                                       'food_predicted_as_other_food': float((c[1:, 1:].sum() - np.trace(c[1:, 1:])) / wrong)}
    (RESULTS / 'analysis.json').write_text(json.dumps(analysis, indent=2))
    print(json.dumps(analysis, indent=2))
    print(pairs.round(3).to_string(index=False))
    ranked = classes[(classes.id > 0) & (classes.test_images >= MIN_TEST_IMAGES)].sort_values(f'iou_{BEST}')
    print(ranked.tail(10).round(3).to_string(index=False), ranked.head(12).round(3).to_string(index=False), sep='\n')

    dataset = SegmentationDataset(ROOT / 'member1_outputs', 'test')
    segmenters = {m: FoodSegmenter(ROOT / 'segmentation/runs' / r / 'best.pt') for m, r in RUNS.items()}
    order = images[BEST].sort_values('miou').reset_index(drop=True)
    typical = [order.iloc[int(q * (len(order) - 1))] for q in (.9, .7, .5, .3, .1)]
    plot_examples(dataset, segmenters, [(r.id, f'{q}th percentile: {r.miou:.2f}') for q, r in zip((90, 70, 50, 30, 10), typical)],
                  names, 'examples_by_percentile')
    plot_examples(dataset, segmenters, [(r.id, f'Image mIoU {r.miou:.2f}') for r in order.head(6).itertuples()], names, 'worst_examples')


if __name__ == '__main__':
    main()
