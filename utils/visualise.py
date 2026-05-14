"""
Visualisation helpers for change detection results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def tensor_to_rgb(t: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) tensor (first 3 channels) to uint8 HWC numpy."""
    arr = t[:3].permute(1, 2, 0).cpu().numpy()
    arr = np.clip(arr, 0, 1)
    return (arr * 255).astype(np.uint8)


def save_prediction_grid(
    pre: torch.Tensor,
    post: torch.Tensor,
    target: torch.Tensor,
    logits: torch.Tensor,
    save_path: str,
    filename: str = "predictions.png",
    n_samples: int = 5,
    threshold: float = 0.5,
):
    """
    Save a grid of n_samples rows:
      [Pre EO | Post EO | Ground Truth | Prediction | Overlay]
    """
    os.makedirs(save_path, exist_ok=True)
    preds = (torch.sigmoid(logits).squeeze(1) >= threshold).cpu().numpy()   # B H W
    n = min(n_samples, pre.shape[0])

    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Pre-event (EO)", "Post-event (EO)", "Ground Truth", "Prediction", "Overlay"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11)

    for i in range(n):
        pre_rgb  = tensor_to_rgb(pre[i])
        post_rgb = tensor_to_rgb(post[i])
        gt       = target[i].cpu().numpy()
        pred     = preds[i]

        # Overlay: green=TP, red=FP, blue=FN
        overlay = post_rgb.copy()
        tp_mask = (pred == 1) & (gt == 1)
        fp_mask = (pred == 1) & (gt == 0)
        fn_mask = (pred == 0) & (gt == 1)
        overlay[tp_mask] = [0,   200,   0]   # green  TP
        overlay[fp_mask] = [220,   0,   0]   # red    FP
        overlay[fn_mask] = [0,    80, 220]   # blue   FN

        axes[i, 0].imshow(pre_rgb)
        axes[i, 1].imshow(post_rgb)
        axes[i, 2].imshow(gt,   cmap="gray", vmin=0, vmax=1)
        axes[i, 3].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 4].imshow(overlay)

        for j in range(5):
            axes[i, j].axis("off")

    plt.tight_layout()
    out = os.path.join(save_path, filename)
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved prediction grid -> {out}")


def save_confusion_matrix(cm: np.ndarray, save_path: str, filename: str = "confusion_matrix.png"):
    """Save a 2x2 confusion matrix plot."""
    os.makedirs(save_path, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    labels = ["No-Change (0)", "Change (1)"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: No-Change", "Pred: Change"])
    ax.set_yticklabels(["True: No-Change", "True: Change"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)

    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    out = os.path.join(save_path, filename)
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Saved confusion matrix -> {out}")
