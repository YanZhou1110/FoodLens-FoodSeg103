"""Member 2 — multi-label classification on FoodSeg103 (ResNet50 / EfficientNet-B0).

Usage (from repo root):
    python classification/train.py --model resnet50 --epochs 20
    python classification/train.py --model efficientnet_b0 --epochs 20

Outputs go to classification/runs/<model>/:
    best.pt            best checkpoint by val mAP (do NOT commit; too large)
    history.csv        per-epoch train/val loss + val metrics (for loss curves)
    metrics.json       final val + test metrics with the val-tuned threshold
    test_outputs.npz   test probabilities, labels and ids (for error analysis)
"""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision import transforms as T
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.food_dataset import FoodDataset  # shared loader from Member 1

NUM_CLASSES = 103


def build_model(name):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        head = m.fc
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        head = m.classifier
    else:
        raise ValueError(name)
    return m, head


class StrongAugDataset(FoodDataset):
    """Train-only: same manifest/labels, stronger photometric + geometric augmentation.
    Crop scale >= 0.5 so ingredients are rarely cropped out entirely."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tf = T.Compose([
            T.RandomResizedCrop(self.size, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(0.3, 0.3, 0.3, 0.05),
            T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225]),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])

    def __getitem__(self, i):
        r = self.rows[i]; ex = self.raw[r["source"]][r["index"]]
        y = torch.zeros(NUM_CLASSES, dtype=torch.float32)
        for k in r["ingredient_ids"]: y[k - 1] = 1
        return {"image": self.tf(ex["image"].convert("RGB")), "labels": y,
                "id": str(r["source"]) + ":" + str(r["index"])}


class AsymmetricLoss(nn.Module):
    """ASL (Ridnik et al., 2021): down-weights easy negatives, which dominate in 103-way multi-label."""
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gn, self.gp, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        loss_pos = y * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gp
        loss_neg = (1 - y) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gn
        return -(loss_pos + loss_neg).sum(1).mean()


def loader(split, args):
    # Same dataset/manifest/split as make_loader, but with workers for speed.
    if split == "train" and args.aug == "strong":
        ds = StrongAugDataset(ROOT / "member1_outputs", split, size=args.size, augment=True)
    else:
        ds = FoodDataset(ROOT / "member1_outputs", split, size=args.size, augment=(split == "train"))
    return DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"),
                      num_workers=args.workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(42))


@torch.no_grad()
def predict(model, dl, device, criterion):
    model.eval()
    probs, labels, ids, loss_sum, n = [], [], [], 0.0, 0
    for b in dl:
        x, y = b["image"].to(device, non_blocking=True), b["labels"].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        loss_sum += criterion(logits.float(), y).item() * len(y); n += len(y)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.cpu().numpy()); ids += list(b["id"])
    return np.concatenate(probs), np.concatenate(labels), ids, loss_sum / n


def metrics(probs, labels, thr):
    pred = (probs >= thr).astype(int)
    out = {"threshold": float(thr)}
    present = labels.sum(0) > 0  # val lacks some rare classes; macro metrics over present classes only
    for avg in ["micro", "macro"]:
        p, r, f, _ = precision_recall_fscore_support(labels, pred, average=avg, zero_division=0,
                                                     labels=np.where(present)[0])
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    out["mAP_macro"] = float(average_precision_score(labels[:, present], probs[:, present], average="macro"))
    out["mAP_micro"] = float(average_precision_score(labels, probs, average="micro"))
    out["n_classes_present"] = int(present.sum())
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def tune_threshold(probs, labels):
    grid = np.arange(0.05, 0.96, 0.05)
    scores = [metrics(probs, labels, t)["micro_f1"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet50", choices=["resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pos_weight", action="store_true", help="weight positives by class rarity")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"])
    ap.add_argument("--loss", default="bce", choices=["bce", "asl"])
    ap.add_argument("--head_mult", type=float, default=10.0, help="head lr = lr * head_mult")
    ap.add_argument("--tag", default="", help="suffix for the run folder name")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = args.model + ("_pw" if args.pos_weight else "")
    if args.aug != "basic": name += "_" + args.aug
    if args.loss != "bce": name += "_" + args.loss
    if args.size != 224: name += f"_{args.size}"
    if args.tag: name += "_" + args.tag
    out = ROOT / "classification" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, test_dl = loader("train", args), loader("val", args), loader("test", args)

    pw = None
    if args.pos_weight:  # computed from the train split only
        Y = np.zeros((len(train_dl.dataset.rows), NUM_CLASSES))
        for i, r in enumerate(train_dl.dataset.rows):
            for k in r["ingredient_ids"]: Y[i, k - 1] = 1
        pos = Y.sum(0).clip(min=1)
        pw = torch.tensor(np.sqrt((len(Y) - pos) / pos), dtype=torch.float32, device=device).clamp(max=20)
    criterion = AsymmetricLoss() if args.loss == "asl" else nn.BCEWithLogitsLoss(pos_weight=pw)
    eval_criterion = nn.BCEWithLogitsLoss()  # val loss always plain BCE so runs are comparable

    model, head = build_model(args.model)
    model.to(device)
    head_ids = {id(p) for p in head.parameters()}
    params = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr},
              {"params": list(head.parameters()), "lr": args.lr * args.head_mult}]
    opt = torch.optim.AdamW(params, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * args.head_mult],
                                                total_steps=args.epochs * len(train_dl), pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best, bad, hist = -1, 0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0, tl, n = time.time(), 0.0, 0
        for b in train_dl:
            x, y = b["image"].to(device, non_blocking=True), b["labels"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); n += len(y)
        vp, vy, _, vl = predict(model, val_dl, device, eval_criterion)
        m = metrics(vp, vy, 0.5)
        row = {"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_mAP": m["mAP_macro"],
               "val_micro_f1@0.5": m["micro_f1"], "val_macro_f1@0.5": m["macro_f1"], "sec": time.time() - t0}
        hist.append(row); print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        if m["mAP_macro"] > best:
            best, bad = m["mAP_macro"], 0
            torch.save({"model": args.model, "state_dict": model.state_dict(), "args": vars(args)}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)

    # Final: reload best, tune threshold on VAL only, then evaluate TEST once.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["state_dict"])
    vp, vy, _, _ = predict(model, val_dl, device, eval_criterion)
    thr = tune_threshold(vp, vy)
    t0 = time.time()
    tp, ty, tids, _ = predict(model, test_dl, device, eval_criterion)
    res = {"model": args.model, "args": vars(args), "best_val_mAP": best,
           "val": metrics(vp, vy, thr), "test": metrics(tp, ty, thr),
           "test_images_per_sec": len(ty) / (time.time() - t0),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "test_outputs.npz", probs=tp, labels=ty, ids=np.array(tids))
    print(json.dumps(res["test"], indent=2))


if __name__ == "__main__":
    main()
