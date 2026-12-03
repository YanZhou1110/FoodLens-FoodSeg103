"""Run a trained segmentation model on one photo. This is the entry point for the app.

    from segmentation.inference import FoodSegmenter
    segmenter = FoodSegmenter()              # load once, e.g. inside st.cache_resource
    result = segmenter.predict(pil_image)
    result['ingredients']                    # list of dicts, largest area first
    result['overlay']                        # PIL image: photo with colored ingredients
    result['mask']                           # H x W uint8 array of class IDs, 0 = background

From the command line (repository root):
    python -m segmentation.inference photo.jpg --out overlay.png

The dataset is not needed, only the checkpoint and member1_outputs/config.json.
"""
import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from segmentation.models import build_model

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'segmentation/runs/segformer-b1_ce_384/best.pt'  # best model on validation
CONFIG = ROOT / 'member1_outputs/config.json'


def load_names(config=CONFIG):
    """Class ID -> ingredient name. Some source names have stray spaces."""
    labels = json.loads(Path(config).read_text())['id2label']
    return {int(k): v.strip() for k, v in labels.items()}


def make_palette():
    """One fixed RGB color per class ID, so an ingredient has the same color in every image."""
    colors = [(0, 0, 0)]
    for i in range(1, 256):
        rgb = colorsys.hsv_to_rgb(i * .618034 % 1, (.9, .6, .75)[i % 3], (.95, .95, .7)[i % 3])
        colors.append(tuple(round(255 * c) for c in rgb))
    return np.array(colors, np.uint8)


PALETTE = make_palette()


def draw_overlay(image, mask, alpha=.55):
    """Blend class colors over the photo. Background stays unchanged."""
    photo = np.asarray(image.convert('RGB'), np.float32)
    blended = np.where(mask[..., None] > 0, (1 - alpha) * photo + alpha * PALETTE[mask], photo)
    return Image.fromarray(blended.round().astype(np.uint8))


class FoodSegmenter:
    def __init__(self, checkpoint=CHECKPOINT, config=CONFIG, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.device, self.size, self.names = device, saved['size'], load_names(config)
        self.model = build_model(saved['model_name'], pretrained=False, device=device)
        self.model.load_state_dict(saved['state_dict'])
        self.model.eval()

    def preprocess(self, image):
        """Same steps as validation and test images in utils/food_dataset.py."""
        image = F.resize(image, [self.size, self.size], InterpolationMode.BILINEAR, antialias=True)
        return F.normalize(F.to_tensor(image), [.485, .456, .406], [.229, .224, .225])

    @torch.inference_mode()
    def predict(self, image, min_area=.005):
        """Segment one PIL image.

        Regions of an ingredient covering less than `min_area` of the photo in total are
        treated as noise and become background, so mask, overlay and list always agree.
        Use min_area=0 for the raw model output.
        """
        image = ImageOps.exif_transpose(image).convert('RGB')  # phone photos store rotation separately
        logits = self.model(self.preprocess(image)[None].to(self.device))[0]
        confidence, mask = (t.cpu().numpy() for t in logits.float().softmax(0).max(0))
        mask = mask.astype(np.uint8)

        ingredients, food = [], 0
        for i in np.unique(mask):
            region = mask == i
            if i == 0:
                continue
            if region.mean() < min_area:
                mask[region] = 0
                continue
            food += region.mean()
            ingredients.append({'id': int(i), 'name': self.names[int(i)],
                                'area_of_image': float(region.mean()),
                                'confidence': float(confidence[region].mean()),
                                'color': '#%02x%02x%02x' % tuple(PALETTE[i])})
        for item in ingredients:
            item['area_of_food'] = float(item['area_of_image'] / food)
        ingredients.sort(key=lambda item: -item['area_of_image'])

        full = np.asarray(Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST))
        return {'ingredients': ingredients, 'mask': full, 'overlay': draw_overlay(image, full)}


def main():
    p = argparse.ArgumentParser(description='Segment the ingredients in one photo.')
    p.add_argument('image')
    p.add_argument('--out', default='overlay.png')
    p.add_argument('--checkpoint', default=CHECKPOINT)
    args = p.parse_args()
    result = FoodSegmenter(args.checkpoint).predict(Image.open(args.image))
    print(f"{'ingredient':24}{'% of image':>11}{'% of food':>11}{'confidence':>12}")
    for r in result['ingredients']:
        print(f"{r['name']:24}{r['area_of_image']:>11.1%}{r['area_of_food']:>11.1%}{r['confidence']:>12.2f}")
    result['overlay'].save(args.out)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
