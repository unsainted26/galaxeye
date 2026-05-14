"""
eval.py — Evaluate a trained model on val and/or test splits.

Usage:
    # Evaluate on test split using best checkpoint
    python eval.py --weights checkpoints/best_model.pth --split test

    # Evaluate on val split
    python eval.py --weights checkpoints/best_model.pth --split val

    # Override data path
    python eval.py --weights checkpoints/best_model.pth --data_path /path/to/dataset --split test
"""

import argparse
import os
import json

import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import EOSARDataset
from models.siamese_unet import SiameseUNet
from losses.combined_loss import CombinedLoss
from utils.metrics import MetricTracker, print_metrics
from utils.visualise import save_prediction_grid, save_confusion_matrix


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    return ckpt


@torch.no_grad()
def evaluate_split(model, loader, criterion, device, threshold=0.5, vis_dir=None, split="test"):
    model.eval()
    total_loss = 0.0
    tracker = MetricTracker(threshold=threshold)

    all_pre, all_post, all_mask, all_logits = [], [], [], []

    for pre, post, mask, fnames in loader:
        pre  = pre.to(device,  non_blocking=True)
        post = post.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            logits = model(pre, post)
            loss, _, _ = criterion(logits, mask)

        total_loss += loss.item()
        tracker.update(logits, mask)

        if len(all_pre) < 10:
            all_pre.append(pre.cpu())
            all_post.append(post.cpu())
            all_mask.append(mask.cpu())
            all_logits.append(logits.cpu())

    metrics = tracker.compute()
    metrics["loss"] = total_loss / len(loader)

    if vis_dir is not None:
        os.makedirs(vis_dir, exist_ok=True)
        vis_pre    = torch.cat(all_pre,    dim=0)[:8]
        vis_post   = torch.cat(all_post,   dim=0)[:8]
        vis_mask   = torch.cat(all_mask,   dim=0)[:8]
        vis_logits = torch.cat(all_logits, dim=0)[:8]
        save_prediction_grid(
            pre=vis_pre, post=vis_post,
            target=vis_mask, logits=vis_logits,
            save_path=vis_dir,
            filename=f"{split}_predictions.png",
            n_samples=min(8, vis_pre.shape[0]),
        )
        save_confusion_matrix(
            tracker.confusion_matrix(),
            save_path=vis_dir,
            filename=f"{split}_confusion_matrix.png",
        )

    return metrics, tracker.confusion_matrix()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",   required=True,  help="Path to model checkpoint (.pth)")
    parser.add_argument("--data_path", default=None,   help="Override dataset root path")
    parser.add_argument("--split",     default="test", choices=["val", "test", "both"],
                        help="Which split(s) to evaluate")
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--vis_dir",   default="./visualisations/eval")
    args = parser.parse_args()

    # ---- Config ----
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_root = args.data_path or cfg["data"]["root"]
    image_size = cfg["train"]["image_size"]

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load checkpoint ----
    print(f"Loading checkpoint: {args.weights}")
    ckpt = load_checkpoint(args.weights, device)

    model = SiameseUNet(
        in_channels=cfg["model"]["in_channels"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded from epoch {ckpt.get('epoch', '?')}")

    criterion = CombinedLoss(
        dice_weight=cfg["loss"]["dice_weight"],
        focal_weight=cfg["loss"]["focal_weight"],
        focal_alpha=cfg["loss"]["focal_alpha"],
        focal_gamma=cfg["loss"]["focal_gamma"],
        dice_smooth=cfg["loss"]["dice_smooth"],
    )

    splits_to_eval = ["val", "test"] if args.split == "both" else [args.split]
    all_results = {}

    for split in splits_to_eval:
        print(f"\n{'='*50}")
        print(f"Evaluating on: {split}")

        ds = EOSARDataset(data_root, split=split, image_size=image_size)
        loader = DataLoader(
            ds,
            batch_size=cfg["eval"]["batch_size"],
            shuffle=False,
            num_workers=cfg["eval"]["num_workers"],
        )

        metrics, cm = evaluate_split(
            model, loader, criterion, device,
            threshold=args.threshold,
            vis_dir=os.path.join(args.vis_dir, split),
            split=split,
        )

        print_metrics(metrics, split=split.upper())
        print(f"\nConfusion Matrix (rows=True, cols=Pred):")
        print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
        print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

        all_results[split] = {
            "iou":       round(metrics["iou"],       4),
            "precision": round(metrics["precision"], 4),
            "recall":    round(metrics["recall"],    4),
            "f1":        round(metrics["f1"],        4),
            "tp": int(cm[1,1]), "fp": int(cm[0,1]),
            "fn": int(cm[1,0]), "tn": int(cm[0,0]),
        }

    # ---- Save results ----
    os.makedirs(args.vis_dir, exist_ok=True)
    results_path = os.path.join(args.vis_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved -> {results_path}")

    # Print summary table
    print("\n" + "="*60)
    print(f"{'Split':<8} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-"*60)
    for split, m in all_results.items():
        print(f"{split:<8} {m['iou']:>8.4f} {m['precision']:>10.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
