"""
explore_data.py — Dataset EDA before modelling.

Produces:
  - Class distribution across all splits
  - Sample count per split
  - Visual grid of sample images with masks
  - Image statistics (mean, std per channel)

Usage:
    python explore_data.py --data_root ./dataset --out_dir ./eda
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict


def remap_labels(mask):
    """
    Remap GalaxEye 4-class labels to binary.
      0 (Background) -> 0  No-Change
      1 (Intact)     -> 0  No-Change
      2 (Damaged)    -> 1  Change
      3 (Destroyed)  -> 1  Change
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    binary = np.zeros_like(mask, dtype=np.uint8)
    binary[mask >= 2] = 1
    return binary


def analyse_split(root, split, out_dir):
    split_dir  = os.path.join(root, split)
    pre_dir    = os.path.join(split_dir, "pre-event")
    post_dir   = os.path.join(split_dir, "post-event")
    target_dir = os.path.join(split_dir, "target")

    exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
    files = sorted(f for f in os.listdir(pre_dir) if os.path.splitext(f)[1].lower() in exts)

    n_total_px   = 0
    n_change_px  = 0
    n_samples    = 0
    orig_dist    = defaultdict(int)
    channel_sums = np.zeros(4, dtype=np.float64)
    channel_sq   = np.zeros(4, dtype=np.float64)
    px_count     = 0

    for fname in files:
        mask_path = os.path.join(target_dir, fname)
        pre_path  = os.path.join(pre_dir,    fname)
        if not os.path.exists(mask_path):
            continue

        # Original class distribution
        mask_orig = np.array(Image.open(mask_path))
        for v in range(4):
            orig_dist[v] += int((mask_orig == v).sum())

        mask_bin = remap_labels(mask_orig)
        n_change_px += int(mask_bin.sum())
        n_total_px  += mask_bin.size
        n_samples   += 1

        # Channel stats from pre-event image
        img = np.array(Image.open(pre_path)).astype(np.float32) / 255.0
        if img.ndim == 2:
            img = np.stack([img]*4, axis=-1)
        elif img.shape[-1] == 3:
            gray = 0.299*img[...,0] + 0.587*img[...,1] + 0.114*img[...,2]
            img  = np.concatenate([img, gray[..., np.newaxis]], axis=-1)
        elif img.shape[-1] >= 4:
            img = img[..., :4]

        h, w, c = img.shape
        for ch in range(min(c, 4)):
            channel_sums[ch] += img[..., ch].sum()
            channel_sq[ch]   += (img[..., ch]**2).sum()
        px_count += h * w

    change_ratio = n_change_px / max(n_total_px, 1)
    means = channel_sums / max(px_count, 1)
    stds  = np.sqrt(channel_sq / max(px_count, 1) - means**2)

    print(f"\n[{split.upper()}]  {n_samples} samples")
    print(f"  Total pixels  : {n_total_px:,}")
    print(f"  Change pixels : {n_change_px:,}  ({change_ratio*100:.2f}%)")
    print(f"  No-change px  : {n_total_px - n_change_px:,}  ({(1-change_ratio)*100:.2f}%)")
    print(f"  Original class counts: { {k: v for k,v in sorted(orig_dist.items())} }")
    print(f"  Channel means (R G B SAR): {means.round(4)}")
    print(f"  Channel stds  (R G B SAR): {stds.round(4)}")

    return {
        "split": split,
        "n_samples": n_samples,
        "n_total_px": n_total_px,
        "n_change_px": n_change_px,
        "change_ratio": change_ratio,
        "orig_dist": dict(orig_dist),
        "means": means.tolist(),
        "stds":  stds.tolist(),
        "files": files,
    }


def save_sample_grid(root, split, files, out_dir, n=5):
    split_dir  = os.path.join(root, split)
    pre_dir    = os.path.join(split_dir, "pre-event")
    post_dir   = os.path.join(split_dir, "post-event")
    target_dir = os.path.join(split_dir, "target")

    chosen = files[:n]
    fig, axes = plt.subplots(n, 3, figsize=(12, 4*n))
    if n == 1:
        axes = axes[np.newaxis, :]

    axes[0, 0].set_title("Pre-event (EO)", fontsize=11)
    axes[0, 1].set_title("Post-event (EO)", fontsize=11)
    axes[0, 2].set_title("Binary Mask (remapped)", fontsize=11)

    for i, fname in enumerate(chosen):
        pre  = np.array(Image.open(os.path.join(pre_dir,    fname)))
        post = np.array(Image.open(os.path.join(post_dir,   fname)))
        mask = np.array(Image.open(os.path.join(target_dir, fname)))
        mask_bin = remap_labels(mask)

        def to_rgb(arr):
            if arr.ndim == 2:
                return np.stack([arr]*3, axis=-1)
            return arr[..., :3]

        axes[i, 0].imshow(to_rgb(pre))
        axes[i, 1].imshow(to_rgb(post))
        axes[i, 2].imshow(mask_bin, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_ylabel(fname, fontsize=7)
        for j in range(3):
            axes[i, j].axis("off")

    plt.suptitle(f"{split.upper()} — Sample images", fontsize=13)
    plt.tight_layout()
    out = os.path.join(out_dir, f"{split}_samples.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print(f"  Sample grid saved -> {out}")


def save_class_distribution(stats_list, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = ["steelblue", "tomato"]

    for ax, stats in zip(axes, stats_list):
        split  = stats["split"]
        ratios = [1 - stats["change_ratio"], stats["change_ratio"]]
        bars   = ax.bar(["No-Change", "Change"], ratios, color=colors)
        ax.set_title(f"{split.upper()} — Class distribution")
        ax.set_ylabel("Fraction of pixels")
        ax.set_ylim(0, 1.05)
        for bar, r in zip(bars, ratios):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{r*100:.1f}%", ha="center", fontsize=10)

    plt.tight_layout()
    out = os.path.join(out_dir, "class_distribution.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print(f"Class distribution chart saved -> {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="./dataset")
    parser.add_argument("--out_dir",   default="./eda")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stats_all = []

    for split in ["train", "val", "test"]:
        split_dir = os.path.join(args.data_root, split)
        if not os.path.isdir(split_dir):
            print(f"  Skipping {split} (not found at {split_dir})")
            continue

        stats = analyse_split(args.data_root, split, args.out_dir)
        stats_all.append(stats)
        save_sample_grid(args.data_root, split, stats["files"], args.out_dir)

    if stats_all:
        save_class_distribution(stats_all, args.out_dir)

    print("\nEDA complete.")


if __name__ == "__main__":
    main()