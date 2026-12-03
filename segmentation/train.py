"""Train one segmentation model. Run from the repository root:

    python -m segmentation.train --model unet
    python -m segmentation.train --model segformer-b2 --loss ce_dice
    python -m segmentation.train --model unet --overfit 8 --epochs 60   # sanity check

Each run writes to segmentation/runs/<name>/:
    best.pt       weights with the highest validation mIoU
    last.pt       full training state, used by --resume
    history.csv   losses and validation metrics per epoch
    curves.png    the same as a figure
    config.json   the settings of the run
Only the train and val splits are read here. The test split is for final evaluation.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from segmentation.dataset import make_seg_loader
from segmentation.losses import SegmentationLoss
from segmentation.metrics import SegmentationMetrics
from segmentation.models import MODEL_NAMES, build_model

BACKBONE_LR = {'unet': 1e-4, 'segformer': 6e-5}
# Settings that must not change when a run is resumed.
FIXED = ('model', 'loss', 'size', 'batch_size', 'epochs', 'lr', 'seed', 'overfit')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=MODEL_NAMES)
    p.add_argument('--loss', default='ce', choices=['ce', 'ce_dice'])
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--size', type=int, default=384, help='input side in pixels, a multiple of 32')
    p.add_argument('--lr', type=float, help='backbone learning rate; the new layers use 10x this')
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', default='member1_outputs', help='folder with config.json and manifest.jsonl')
    p.add_argument('--out', default='segmentation/runs')
    p.add_argument('--name', help='run name; default is built from model, loss and size')
    p.add_argument('--resume', action='store_true', help='continue from last.pt')
    p.add_argument('--overfit', type=int, metavar='N', help='train and evaluate on the same N training images')
    p.add_argument('--no-pretrained', action='store_true')
    args = p.parse_args(argv)
    if args.size % 32:
        p.error('--size must be a multiple of 32')
    args.lr = args.lr or BACKBONE_LR[args.model.split('-')[0]]
    args.name = args.name or f'{args.model}_{args.loss}_{args.size}' + (f'_overfit{args.overfit}' if args.overfit else '')
    return args


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def make_optimizer(model, lr, weight_decay):
    """10x learning rate for new layers; no weight decay on biases and normalization layers."""
    backbone = {id(p) for p in model.backbone_parameters()}
    groups = {}
    for p in model.parameters():
        groups.setdefault((id(p) in backbone, p.ndim > 1), []).append(p)
    return torch.optim.AdamW([{'params': ps, 'lr': lr if old else lr * 10, 'weight_decay': weight_decay if decay else 0.}
                              for (old, decay), ps in groups.items()])


def make_scheduler(optimizer, total_steps):
    """Linear warm-up over the first 5% of steps, then polynomial decay to zero."""
    warmup = max(1, int(.05 * total_steps))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0., 1 - (step - warmup) / max(1, total_steps - warmup)) ** .9
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device):
    model.train()
    total = seen = 0
    for batch in loader:
        image, mask = batch['image'].to(device), batch['mask'].to(device)
        with torch.autocast('cuda', torch.float16, enabled=device == 'cuda'):
            logits = model(image)
        loss = criterion(logits, mask)
        if not torch.isfinite(loss):
            raise RuntimeError('Loss is not finite; try a lower --lr')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(image)
        seen += len(image)
    return total / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    metrics = SegmentationMetrics()
    total = seen = 0
    for batch in loader:
        image, mask = batch['image'].to(device), batch['mask'].to(device)
        with torch.autocast('cuda', torch.float16, enabled=device == 'cuda'):
            logits = model(image)
        total += criterion(logits, mask).item() * len(image)
        seen += len(image)
        metrics.update(logits.argmax(1), mask)
    return total / seen, metrics


def save_history(history, folder, title):
    with open(folder / 'history.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    epochs = [h['epoch'] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, [h['train_loss'] for h in history], label='train')
    left.plot(epochs, [h['val_loss'] for h in history], label='validation')
    left.set(xlabel='Epoch', ylabel='Loss', title='Loss')
    for key, label in (('miou', 'mIoU'), ('mdice', 'Dice'), ('pixel_accuracy', 'Pixel accuracy')):
        right.plot(epochs, [h[key] for h in history], label=label)
    right.set(xlabel='Epoch', ylabel='Score', ylim=(0, 1), title='Validation metrics')
    for ax in (left, right):
        ax.legend()
        ax.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(folder / 'curves.png', dpi=160)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = pick_device()
    folder = Path(args.out) / args.name
    if (folder / 'last.pt').exists() and not args.resume:
        raise SystemExit(f'{folder} already holds a run. Use --resume to continue it or --name for a new one.')

    common = dict(size=args.size, batch_size=args.batch_size, workers=args.workers, seed=args.seed)
    if args.overfit:
        train = make_seg_loader(args.data, 'train', augment=False, limit=args.overfit, **common)
        val = train
    else:
        train = make_seg_loader(args.data, 'train', **common)
        val = make_seg_loader(args.data, 'val', **common)

    model = build_model(args.model, pretrained=not (args.no_pretrained or args.resume), device=device)
    criterion = SegmentationLoss(args.loss)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs * len(train))
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    history, best, start = [], -1., 1

    if args.resume:
        state = torch.load(folder / 'last.pt', map_location=device, weights_only=True)
        changed = [k for k in FIXED if state['args'][k] != getattr(args, k)]
        if changed:
            raise SystemExit(f'Cannot resume: these settings differ from the saved run: {changed}')
        for key, part in (('model', model), ('optimizer', optimizer), ('scheduler', scheduler), ('scaler', scaler)):
            part.load_state_dict(state[key])
        history, best = state['history'], state['best']
        start = history[-1]['epoch'] + 1

    folder.mkdir(parents=True, exist_ok=True)
    parameters = sum(p.numel() for p in model.parameters())
    (folder / 'config.json').write_text(json.dumps({**vars(args), 'device': device, 'parameters': parameters}, indent=2))
    print(f'{args.name}: {parameters / 1e6:.1f}M parameters, {device}, {len(train.dataset)} train / {len(val.dataset)} val images')

    for epoch in range(start, args.epochs + 1):
        began = time.time()
        train.generator.manual_seed(args.seed + epoch)
        train_loss = train_epoch(model, train, criterion, optimizer, scheduler, scaler, device)
        val_loss, metrics = evaluate(model, val, criterion, device)
        scores = metrics.compute()
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, **scores,
                        'seconds': round(time.time() - began, 1)})
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.3f}  val {val_loss:.3f}  mIoU {scores['miou']:.4f}  "
              f"Dice {scores['mdice']:.4f}  acc {scores['pixel_accuracy']:.4f}  {history[-1]['seconds']:.0f}s", flush=True)
        if scores['miou'] > best:
            best = scores['miou']
            torch.save({'model_name': args.model, 'size': args.size, 'epoch': epoch, 'val': scores,
                        'state_dict': model.state_dict()}, folder / 'best.pt')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'history': history, 'best': best, 'args': vars(args)}, folder / 'last.pt')
        save_history(history, folder, args.name)
    print(f'Best validation mIoU {best:.4f}. Saved to {folder}')


if __name__ == '__main__':
    main()
