"""Member 2 — inference for the multi-label ingredient classifier (for the Streamlit app, Member 4).

Python use:
    from classification.predict import IngredientClassifier
    clf = IngredientClassifier("classification/runs/efficientnet_b0_strong_384")
    clf.predict(pil_image)   # -> [{"id": 84, "ingredient": "carrot", "confidence": 0.93}, ...]

Command line:
    python classification/predict.py --run classification/runs/efficientnet_b0_strong_384 img1.jpg img2.jpg
    python classification/predict.py --run classification/runs/resnet50_strong_384 --benchmark

A run folder needs best.pt (weights) and metrics.json (holds the decision threshold, tuned on validation).
Preprocessing matches evaluation exactly: resize to size x size (bilinear, antialias), ImageNet normalization.
"""
import argparse, json, time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 103


def _build(name):
    if name == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    else:
        raise ValueError(name)
    return m


class IngredientClassifier:
    def __init__(self, run_dir, device=None, threshold=None):
        run_dir = Path(run_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(run_dir / "best.pt", map_location="cpu")
        self.size = int(ck["args"].get("size", 224))
        self.model = _build(ck["model"]); self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)
        self.name = ck["model"]
        metrics = json.loads((run_dir / "metrics.json").read_text())
        self.threshold = float(threshold if threshold is not None else metrics["test"]["threshold"])
        cfg = json.loads((ROOT / "member1_outputs" / "config.json").read_text())
        self.labels = [cfg["id2label"][str(i)].strip() for i in range(1, NUM_CLASSES + 1)]

    def preprocess(self, img):
        img = img.convert("RGB")
        img = F.resize(img, [self.size, self.size], InterpolationMode.BILINEAR, antialias=True)
        return F.normalize(F.to_tensor(img), [.485, .456, .406], [.229, .224, .225])

    @torch.no_grad()
    def probabilities(self, images):
        """images: list of PIL images -> tensor N x 103 of sigmoid probabilities."""
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        return torch.sigmoid(self.model(x).float()).cpu()

    def predict(self, img, top_k_if_empty=3):
        """Ingredients above the threshold, highest confidence first. If none pass, return the
        top_k_if_empty most likely ones flagged above_threshold=False so the app can still show something."""
        p = self.probabilities([img])[0]
        order = torch.argsort(p, descending=True).tolist()
        hits = [j for j in order if p[j] >= self.threshold]
        chosen = hits if hits else order[:top_k_if_empty]
        return [{"id": j + 1, "ingredient": self.labels[j], "confidence": round(float(p[j]), 4),
                 "above_threshold": bool(p[j] >= self.threshold)} for j in chosen]

    @torch.no_grad()
    def benchmark(self, batch_sizes=(1, 32), iters=50):
        """Pure model forward time (no data loading), for the deployment analysis."""
        out = {}
        for bs in batch_sizes:
            x = torch.randn(bs, 3, self.size, self.size, device=self.device)
            for _ in range(10): self.model(x)
            if self.device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters): self.model(x)
            if self.device.type == "cuda": torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            out[f"batch{bs}"] = {"ms_per_batch": round(dt * 1000, 2), "images_per_sec": round(bs / dt, 1)}
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with best.pt + metrics.json")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    clf = IngredientClassifier(a.run, device=a.device)
    print(f"model={clf.name} size={clf.size} threshold={clf.threshold:.2f} device={clf.device} "
          f"params={sum(p.numel() for p in clf.model.parameters()) / 1e6:.1f}M "
          f"weights={(Path(a.run) / 'best.pt').stat().st_size / 1e6:.0f}MB")
    if a.benchmark:
        print(json.dumps(clf.benchmark(), indent=2))
    for path in a.images:
        print(path, json.dumps(clf.predict(Image.open(path)), ensure_ascii=False))


if __name__ == "__main__":
    main()
