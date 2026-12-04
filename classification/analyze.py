"""Member 2 — figures, tables and error analysis for all classification runs.

Usage (from repo root):
    python classification/analyze.py                  # all runs in classification/runs/
    python classification/analyze.py --show 12        # + image grid of the 12 worst test predictions per run

Reads runs/<run>/{history.csv, metrics.json, test_outputs.npz}; writes to classification/figures/:
    results_table.csv / .md     test metrics of every run (report table)
    metrics_comparison.png      grouped bars, test metrics per run
    val_curves.png              val mAP and val BCE loss per epoch, all runs
    loss_<run>.png              train vs val loss for one run
    per_class_<run>.csv         AP / P / R / F1 + train & test counts per ingredient
    ap_vs_freq_<run>.png        per-class AP vs number of training images
    ap_vs_size_<run>.png        per-class AP vs median share of the image the ingredient covers
    best_worst_<run>.png        15 easiest / 15 hardest ingredients by AP
    errors_<run>.csv            per-image false positives / false negatives
    confusions_<run>.csv        most frequent (missed -> wrongly predicted) ingredient pairs
    worst_<run>.png             (--show) image grid with true vs predicted labels
"""
import argparse, json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "classification" / "runs"
FIG = ROOT / "classification" / "figures"

# Categorical slots in fixed order (validated: CVD + normal-vision separation pass).
# Contrast of slots 2-5 vs white is < 3:1, so every bar carries a value label.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_runs(skip):
    runs = {}
    for d in sorted(RUNS.iterdir()):
        if not (d / "metrics.json").exists() or any(s in d.name for s in skip):
            continue
        runs[d.name] = {"metrics": json.loads((d / "metrics.json").read_text()),
                        "history": pd.read_csv(d / "history.csv") if (d / "history.csv").exists() else None,
                        "npz": d / "test_outputs.npz"}
    return runs


def label_names():
    cfg = json.loads((ROOT / "member1_outputs" / "config.json").read_text())
    return [cfg["id2label"][str(i)].strip() for i in range(1, 104)], cfg


def train_counts():
    """Per class: number of training images, and median share of the image the ingredient covers
    (pixels of that ingredient / all pixels, over training images that contain it)."""
    c = np.zeros(103, int); frac = [[] for _ in range(103)]
    for line in (ROOT / "member1_outputs" / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"] == "train":
            total = max(sum(r["pixel_counts"]), 1)
            for k in r["ingredient_ids"]:
                c[k - 1] += 1; frac[k - 1].append(r["pixel_counts"][k] / total)
    med = np.array([np.median(f) if f else np.nan for f in frac])
    return c, med


def results_table(runs):
    rows = []
    for name, r in runs.items():
        t, a = r["metrics"]["test"], r["metrics"]["args"]
        rows.append({"run": name, "model": a["model"], "aug": a.get("aug", "basic"), "loss": a.get("loss", "bce"),
                     "size": a.get("size", 224), "epochs_run": len(r["history"]) if r["history"] is not None else None,
                     "threshold": round(t["threshold"], 2),
                     "mAP_macro": t["mAP_macro"], "mAP_micro": t["mAP_micro"],
                     "micro_P": t["micro_precision"], "micro_R": t["micro_recall"], "micro_F1": t["micro_f1"],
                     "macro_P": t["macro_precision"], "macro_R": t["macro_recall"], "macro_F1": t["macro_f1"],
                     "best_val_mAP": r["metrics"]["best_val_mAP"],
                     "params_M": r["metrics"].get("params_M"), "test_img_per_s": r["metrics"].get("test_images_per_sec")})
    df = pd.DataFrame(rows).sort_values("mAP_macro", ascending=False)
    df.to_csv(FIG / "results_table.csv", index=False)
    r3 = df.round(3).astype(str)  # markdown by hand: avoids needing the tabulate package
    md = ["| " + " | ".join(r3.columns) + " |", "|" + "---|" * len(r3.columns)]
    md += ["| " + " | ".join(row) + " |" for row in r3.values]
    (FIG / "results_table.md").write_text("\n".join(md) + "\n")
    return df


def metrics_comparison(df, colors):
    keys = [("mAP_macro", "mAP (macro)"), ("micro_F1", "Micro F1"), ("macro_F1", "Macro F1"),
            ("micro_P", "Micro P"), ("micro_R", "Micro R")]
    n = len(df); w = 0.8 / n; x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(keys) * max(1, n / 2)), 4))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[k] for k, _ in keys]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=colors[row["run"]], label=row["run"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7, color=INK)
    ax.set_xticks(x, [k[1] for k in keys]); ax.set_ylim(0, 1); ax.set_ylabel("Test score")
    ax.grid(axis="x", visible=False)
    ax.set_title("Test-set metrics by run", loc="left", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(FIG / "metrics_comparison.png"); plt.close(fig)


def val_curves(runs, colors):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in runs.items():
        h = r["history"]
        if h is None: continue
        axes[0].plot(h["epoch"], h["val_mAP"], lw=2, color=colors[name], label=name)
        axes[1].plot(h["epoch"], h["val_loss"], lw=2, color=colors[name], label=name)
    axes[0].set(xlabel="Epoch", ylabel="mAP")
    axes[0].set_title("Validation mAP (macro)", loc="left", color=INK)
    axes[1].set(xlabel="Epoch", ylabel="BCE loss")
    axes[1].set_title("Validation loss (BCE for every run)", loc="left", color=INK)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(FIG / "val_curves.png"); plt.close(fig)


def loss_plot(name, r, color):
    h = r["history"]
    if h is None: return
    asl = r["metrics"]["args"].get("loss", "bce") == "asl"
    if not asl:  # same unit on both lines -> one axis
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(h["epoch"], h["train_loss"], lw=2, color=PALETTE[0], label="train")
        ax.plot(h["epoch"], h["val_loss"], lw=2, color=PALETTE[1], label="validation")
        ax.set(xlabel="Epoch", ylabel="BCE loss"); ax.legend()
        ax.set_title(f"{name}: training vs validation loss", loc="left", color=INK)
    else:  # ASL (sum over classes) and BCE are different units -> two stacked panels, never a dual axis
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)
        a1.plot(h["epoch"], h["train_loss"], lw=2, color=PALETTE[0]); a1.set(ylabel="ASL loss")
        a1.set_title(f"{name}: training loss (ASL)", loc="left", color=INK)
        a2.plot(h["epoch"], h["val_loss"], lw=2, color=PALETTE[1]); a2.set(xlabel="Epoch", ylabel="BCE loss")
        a2.set_title("validation loss (BCE)", loc="left", color=INK)
    fig.savefig(FIG / f"loss_{name}.png"); plt.close(fig)


def per_class(name, r, names, tr_counts, color, med_frac):
    d = np.load(r["npz"])
    probs, labels, ids = d["probs"], d["labels"].astype(int), d["ids"]
    thr = r["metrics"]["test"]["threshold"]
    pred = (probs >= thr).astype(int)
    tp = (pred & labels).sum(0); fp = (pred & (1 - labels)).sum(0); fn = ((1 - pred) & labels).sum(0)
    n_test = labels.sum(0)
    ap = np.array([average_precision_score(labels[:, j], probs[:, j]) if n_test[j] > 0 else np.nan for j in range(103)])
    P = np.divide(tp, tp + fp, out=np.zeros(103), where=(tp + fp) > 0)
    R = np.divide(tp, tp + fn, out=np.zeros(103), where=(tp + fn) > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros(103), where=(P + R) > 0)
    pc = pd.DataFrame({"class_id": np.arange(1, 104), "ingredient": names, "train_images": tr_counts,
                       "test_images": n_test, "median_area_pct": 100 * med_frac, "AP": ap, "precision": P, "recall": R, "F1": F,
                       "TP": tp, "FP": fp, "FN": fn}).sort_values("AP", ascending=False)
    pc.to_csv(FIG / f"per_class_{name}.csv", index=False)

    # AP vs training frequency (single series -> no legend; title names it)
    ok = ~np.isnan(ap)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(tr_counts[ok].clip(min=1), ap[ok], s=28, color=color, edgecolor="white", linewidth=1)
    for j in np.argsort(ap[ok])[:4].tolist() + np.argsort(-ap[ok])[:3].tolist():
        jj = np.where(ok)[0][j]
        ax.annotate(names[jj], (max(tr_counts[jj], 1), ap[jj]), fontsize=7, color=INK2,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set(xlabel="Training images containing the ingredient (log)", ylabel="Test AP")
    rho = pd.Series(ap[ok]).corr(pd.Series(np.log(tr_counts[ok].clip(min=1))), method="spearman")
    ax.set_title(f"{name}: per-ingredient AP vs training frequency (Spearman ρ = {rho:.2f})", loc="left",
                 color=INK, fontsize=9)
    fig.savefig(FIG / f"ap_vs_freq_{name}.png"); plt.close(fig)

    # AP vs how much of the image the ingredient covers (small garnish-type ingredients are harder)
    ok2 = ok & ~np.isnan(med_frac)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(100 * med_frac[ok2], ap[ok2], s=28, color=color, edgecolor="white", linewidth=1)
    for jj in np.where(ok2)[0][np.argsort(med_frac[ok2])[:5]]:
        ax.annotate(names[jj], (100 * med_frac[jj], ap[jj]), fontsize=7, color=INK2,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_ylim(0, 1.05)
    ax.set(xlabel="Median share of the image covered by the ingredient, % (log)", ylabel="Test AP")
    rho2 = pd.Series(ap[ok2]).corr(pd.Series(med_frac[ok2]), method="spearman")
    ax.set_title(f"{name}: per-ingredient AP vs ingredient size (Spearman ρ = {rho2:.2f})", loc="left",
                 color=INK, fontsize=9)
    fig.savefig(FIG / f"ap_vs_size_{name}.png"); plt.close(fig)

    # 15 easiest / 15 hardest (only classes with >= 5 test images, so AP is not a fluke)
    stable = pc[pc.test_images >= 5].dropna(subset=["AP"])
    top, bot = stable.head(15), stable.tail(15)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, part, title in [(axes[0], top, "Easiest 15"), (axes[1], bot, "Hardest 15")]:
        part = part.iloc[::-1]
        bars = ax.barh(part.ingredient, part.AP, color=color, height=0.7)
        for b, v, n in zip(bars, part.AP, part.train_images):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f} (n={n})", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, 1.15); ax.set_xlabel("Test AP  (n = training images)"); ax.grid(axis="y", visible=False)
        ax.set_title(f"{title} ingredients", loc="left", color=INK)
    fig.suptitle(name, x=0.01, ha="left", color=INK2, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"best_worst_{name}.png"); plt.close(fig)

    # Per-image errors + confusion pairs (missed ingredient -> ingredient predicted instead, same image)
    rows, pairs = [], Counter()
    for i in range(len(ids)):
        t, p = set(np.where(labels[i])[0]), set(np.where(pred[i])[0])
        miss, extra = t - p, p - t
        for a in miss:
            for b in extra: pairs[(names[a], names[b])] += 1
        rows.append({"id": ids[i], "jaccard": len(t & p) / max(len(t | p), 1),
                     "true": "; ".join(names[j] for j in sorted(t)), "pred": "; ".join(names[j] for j in sorted(p)),
                     "missed_FN": "; ".join(names[j] for j in sorted(miss)),
                     "extra_FP": "; ".join(names[j] for j in sorted(extra)), "n_true": len(t), "n_pred": len(p)})
    err = pd.DataFrame(rows).sort_values("jaccard")
    err.to_csv(FIG / f"errors_{name}.csv", index=False)
    pd.DataFrame([{"missed": a, "predicted_instead": b, "count": c} for (a, b), c in pairs.most_common(30)]
                 ).to_csv(FIG / f"confusions_{name}.csv", index=False)
    return err, rho, rho2


def show_worst(name, err, cfg, k):
    from datasets import load_dataset
    raw = load_dataset(cfg["repo"], revision=cfg["revision"])
    sel = err.head(k); cols = 4; rws = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(cols * 3.6, rws * 4.2))
    for ax in np.atleast_1d(axes).ravel(): ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), sel.iterrows()):
        src, idx = r["id"].split(":")
        ax.imshow(raw[src][int(idx)]["image"].convert("RGB"))
        ax.set_title(f"true: {r['true']}\npred: {r['pred'] or '(none)'}", fontsize=7, color=INK, loc="left", wrap=True)
    fig.suptitle(f"{name}: lowest-Jaccard test images", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / f"worst_{name}.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0, help="also plot the N worst test images per run")
    ap.add_argument("--skip", nargs="*", default=["smoke"], help="skip runs whose name contains any of these")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.skip)
    if not runs: raise SystemExit(f"no runs with metrics.json under {RUNS}")
    names, cfg = label_names(); tr, med = train_counts()
    colors = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(sorted(runs))}  # fixed by name, never by rank

    df = results_table(runs)
    print(df.round(3).to_string(index=False))
    metrics_comparison(df, colors)
    val_curves(runs, colors)
    for n, r in runs.items():
        loss_plot(n, r, colors[n])
        if r["npz"].exists():
            err, rho, rho2 = per_class(n, r, names, tr, colors[n], med)
            print(f"{n}: Spearman(AP, log train count) = {rho:.2f}; Spearman(AP, size) = {rho2:.2f}; "
                  f"images with >=1 error: {(err.jaccard < 1).mean():.1%}")
            if args.show: show_worst(n, err, cfg, args.show)
    print(f"\nwrote figures and tables to {FIG}")


if __name__ == "__main__":
    main()
