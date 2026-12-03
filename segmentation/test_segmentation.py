"""Fast checks on synthetic data; no download needed. Run: python -m pytest segmentation -q"""
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

import utils.food_dataset as shared
from segmentation import evaluate, train
from segmentation.dataset import MEAN, STD, SegmentationDataset
from segmentation.inference import FoodSegmenter
from segmentation.losses import soft_dice_loss
from segmentation.metrics import SegmentationMetrics
from segmentation.models import build_model


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Eight images per split whose gray level is exactly twice the class ID of the pixel."""
    rng = np.random.default_rng(0)
    examples, rows = [], []
    for i in range(16):
        mask = np.zeros((120, 160), np.uint8)
        a, b = rng.integers(1, 104, 2)
        mask[10:70, 20:90], mask[60:110, 80:150] = a, b
        examples.append({'image': Image.fromarray(np.repeat(mask[..., None] * 2, 3, 2)), 'label': Image.fromarray(mask)})
        rows.append({'source': 'train', 'index': i, 'ingredient_ids': sorted({int(a), int(b)}),
                     'split': 'train' if i < 8 else 'val'})
    (tmp_path / 'config.json').write_text(json.dumps({'repo': 'fake', 'revision': 'fake'}))
    (tmp_path / 'manifest.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    monkeypatch.setattr(shared, 'load_dataset', lambda *a, **k: {'train': examples})
    return tmp_path


def test_augmentation_keeps_image_and_mask_aligned(data):
    dataset = SegmentationDataset(data, 'train', size=96, augment=True)
    dataset.jitter = lambda image: image
    for i in range(len(dataset)):
        item = dataset[i]
        gray = (item['image'] * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None])[0] * 255
        assert item['mask'].dtype == torch.int64 and item['mask'].shape == (96, 96)
        assert set(item['mask'].unique().tolist()) <= {0, *dataset.rows[i]['ingredient_ids']}
        # Only pixels on region borders may differ, because the image is interpolated.
        assert ((gray / 2 - item['mask']).abs() < 1).float().mean() > .9


def test_evaluation_data_is_not_augmented(data):
    dataset = SegmentationDataset(data, 'val', size=96, augment=True)
    assert torch.equal(dataset[0]['image'], dataset[0]['image'])
    assert torch.equal(dataset[0]['image'], shared.FoodDataset(data, 'val', 96)[0]['image'])


def test_metrics_match_hand_calculation():
    metrics = SegmentationMetrics(num_classes=4)
    metrics.update(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]))
    metrics.update(torch.tensor([1, 3, 2]), torch.tensor([1, 0, 255]))  # last pixel is ignored
    scores, per_class = metrics.compute(), metrics.per_class()
    assert per_class['iou'][:2].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert per_class['dice'][:2].tolist() == pytest.approx([2 / 4, 4 / 5])
    assert math.isnan(per_class['iou'][2]) and math.isnan(per_class['iou'][3])  # absent from the truth
    assert scores['miou'] == pytest.approx(.5)
    assert scores['miou_foreground'] == pytest.approx(2 / 3)
    assert scores['pixel_accuracy'] == pytest.approx(3 / 5)
    assert scores['classes_evaluated'] == 2


def test_dice_loss_matches_one_hot_version():
    torch.manual_seed(0)
    logits, target = torch.randn(2, 5, 8, 8), torch.randint(0, 4, (2, 8, 8))
    target[0, :2] = 255
    valid = (target != 255)[:, None]
    onehot = torch.nn.functional.one_hot(target.masked_fill(target == 255, 0), 5).permute(0, 3, 1, 2) * valid
    probs = logits.softmax(1) * valid
    dice = (2 * (probs * onehot).sum((0, 2, 3)) + 1) / (probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)
    assert soft_dice_loss(logits, target).item() == pytest.approx(1 - dice[:4].mean().item(), abs=1e-5)


@pytest.mark.parametrize('name', ['unet', 'segformer-b0'])
def test_model_output_shape(name):
    with torch.no_grad():
        assert build_model(name, pretrained=False).eval()(torch.randn(1, 3, 64, 96)).shape == (1, 104, 64, 96)


@pytest.mark.parametrize('name', ['unet', 'segformer-b0'])
def test_train_resume_and_reload(data, name, monkeypatch):
    argv = ['--model', name, '--loss', 'ce_dice', '--size', '64', '--batch-size', '4', '--epochs', '2',
            '--workers', '0', '--no-pretrained', '--data', str(data), '--out', str(data / 'runs'), '--name', 'r']
    real, calls = train.train_epoch, []

    def interrupted(*args):
        if len(calls) == 1:
            raise KeyboardInterrupt
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(train, 'train_epoch', interrupted)
    with pytest.raises(KeyboardInterrupt):
        train.main(argv)
    monkeypatch.setattr(train, 'train_epoch', real)
    with pytest.raises(SystemExit):  # never silently overwrite a run
        train.main(argv)
    train.main(argv + ['--resume'])

    run = data / 'runs' / 'r'
    assert len((run / 'history.csv').read_text().splitlines()) == 3
    assert (run / 'curves.png').exists()
    saved = torch.load(run / 'best.pt', weights_only=True)
    build_model(saved['model_name'], pretrained=False).load_state_dict(saved['state_dict'])


def test_inference_matches_training_preprocessing_and_is_consistent(data):
    model = build_model('unet', pretrained=False)
    torch.save({'model_name': 'unet', 'size': 64, 'state_dict': model.state_dict()}, data / 'm.pt')
    (data / 'names.json').write_text(json.dumps({'id2label': {str(i): f' class {i}' for i in range(104)}}))
    segmenter = FoodSegmenter(data / 'm.pt', data / 'names.json', device='cpu')
    dataset = SegmentationDataset(data, 'val', size=64)
    photo = dataset.raw['train'][dataset.rows[0]['index']]['image']
    assert torch.equal(segmenter.preprocess(photo), dataset[0]['image'])

    with torch.no_grad():  # push the model towards two classes so that the result is not just noise
        segmenter.model.head.bias[[0, 7]] += 100
    for min_area in (0, .005, 1.1):
        result = segmenter.predict(photo.convert('RGBA'), min_area=min_area)
        assert result['mask'].shape == (120, 160) and result['overlay'].size == (160, 120)
        assert {r['id'] for r in result['ingredients']} == set(np.unique(result['mask']).tolist()) - {0}
        if result['ingredients']:
            assert sum(r['area_of_food'] for r in result['ingredients']) == pytest.approx(1)
    assert result['ingredients'] == []  # nothing can cover more than the whole photo


def test_evaluation_on_test_split(data):
    rows = [json.loads(line) for line in (data / 'manifest.jsonl').read_text().splitlines()]
    (data / 'manifest.jsonl').write_text('\n'.join(json.dumps({**r, 'split': 'test'}) for r in rows))
    (data / 'config.json').write_text(json.dumps({'repo': 'fake', 'revision': 'fake', 'id2label': {str(i): str(i) for i in range(104)}}))
    (data / 'runs' / 'r').mkdir(parents=True)
    torch.save({'model_name': 'unet', 'size': 64, 'epoch': 1, 'val': {},
                'state_dict': build_model('unet', pretrained=False).state_dict()}, data / 'runs' / 'r' / 'best.pt')
    argv = ['--run', 'r', '--runs', str(data / 'runs'), '--out', str(data / 'results'), '--data', str(data), '--workers', '0']
    evaluate.main(argv)
    out = data / 'results' / 'r'
    assert json.loads((out / 'test_metrics.json').read_text())['images'] == 16
    assert np.load(out / 'confusion.npy').sum() == 16 * 64 * 64
    with pytest.raises(SystemExit):
        evaluate.main(argv)
