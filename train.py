"""
train.py — Training script for EO-SAR Binary Change Detection.

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --data_root /path/to/dataset
"""

import argparse
import os
import random
import time
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
from torch.utils.tensorboard import SummaryWriter

from data.dataset import EOSARDataset
from models.siamese_unet import SiameseUNet
from losses.combined_loss import CombinedLoss
from utils.metrics import MetricTracker, print_metrics
from utils.visualise import save_prediction_grid, save_confusion_matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  Checkpoint saved -> {path}")


# ---------------------------------------------------------------------------
# One epoch of training  (with gradient accumulation)
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, scaler, accumulate_steps=1):
    model.train()
    total_loss = 0.0
    tracker = MetricTracker()

    optimizer.zero_grad()

    for batch_idx, (pre, post, mask, _) in enumerate(loader):
        pre  = pre.to(device, non_blocking=True)
        post = post.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(pre, post)
            loss, dice_l, focal_l = criterion(logits, mask)
            # Scale loss by accumulation steps so gradients average correctly
            loss_scaled = loss / accumulate_steps

        scaler.scale(loss_scaled).backward()

        # Step only every accumulate_steps batches
        if (batch_idx + 1) % accumulate_steps == 0 or (batch_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item()
        tracker.update(logits.detach(), mask)

        if (batch_idx + 1) % 100 == 0:
            print(
                f"  Step [{batch_idx+1}/{len(loader)}]  "
                f"loss={loss.item():.4f}  dice={dice_l:.4f}  focal={focal_l:.4f}"
            )

    metrics = tracker.compute()
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5):
    model.eval()
    total_loss = 0.0
    tracker = MetricTracker(threshold=threshold)

    all_pre, all_post, all_mask, all_logits = [], [], [], []

    for pre, post, mask, _ in loader:
        pre  = pre.to(device, non_blocking=True)
        post = post.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(pre, post)
            loss, _, _ = criterion(logits, mask)

        total_loss += loss.item()
        tracker.update(logits, mask)

        if len(all_pre) < 5:
            all_pre.append(pre.cpu())
            all_post.append(post.cpu())
            all_mask.append(mask.cpu())
            all_logits.append(logits.cpu())

    metrics = tracker.compute()
    metrics["loss"] = total_loss / len(loader)

    vis_data = {
        "pre":    torch.cat(all_pre,    dim=0)[:8],
        "post":   torch.cat(all_post,   dim=0)[:8],
        "mask":   torch.cat(all_mask,   dim=0)[:8],
        "logits": torch.cat(all_logits, dim=0)[:8],
        "cm":     tracker.confusion_matrix(),
    }
    return metrics, vis_data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--data_root", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root

    set_seed(cfg["train"]["seed"])

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Free any lingering GPU memory before starting
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ---- Datasets ----
    data_root  = cfg["data"]["root"]
    image_size = cfg["train"]["image_size"]

    train_ds = EOSARDataset(data_root, split="train", image_size=image_size)
    val_ds   = EOSARDataset(data_root, split="val",   image_size=image_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cfg["train"]["pin_memory"],
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["eval"]["num_workers"],
        pin_memory=cfg["train"]["pin_memory"],
    )

    accumulate_steps = cfg["train"].get("accumulate_grad_batches", 1)
    eff_batch = cfg["train"]["batch_size"] * accumulate_steps
    print(f"Batch size: {cfg['train']['batch_size']}  |  "
          f"Grad accumulation: {accumulate_steps}  |  "
          f"Effective batch: {eff_batch}")

    # ---- Model ----
    model = SiameseUNet(
        in_channels=cfg["model"]["in_channels"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: SiameseUNet | Trainable params: {n_params/1e6:.2f} M")

    # ---- Loss ----
    criterion = CombinedLoss(
        dice_weight=cfg["loss"]["dice_weight"],
        focal_weight=cfg["loss"]["focal_weight"],
        focal_alpha=cfg["loss"]["focal_alpha"],
        focal_gamma=cfg["loss"]["focal_gamma"],
        dice_smooth=cfg["loss"]["dice_smooth"],
    )

    # ---- Optimiser ----
    optim_cfg = cfg["train"]["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optim_cfg["lr"],
        weight_decay=optim_cfg["weight_decay"],
    )

    sched_cfg = cfg["train"]["scheduler"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=sched_cfg["T_max"],
        eta_min=sched_cfg["eta_min"],
    )

    # AMP scaler (updated API)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # ---- Logging ----
    log_dir  = cfg["output"]["log_dir"]
    vis_dir  = cfg["output"]["vis_dir"]
    ckpt_dir = cfg["output"]["checkpoint_dir"]
    os.makedirs(log_dir,  exist_ok=True)
    os.makedirs(vis_dir,  exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)

    with open(os.path.join(log_dir, "config_snapshot.yaml"), "w") as f:
        yaml.dump(cfg, f)

    # ---- Training loop ----
    best_f1      = 0.0
    patience_ctr = 0
    patience     = cfg["train"]["patience"]
    min_delta    = cfg["train"]["min_delta"]
    history      = []

    epochs    = cfg["train"]["epochs"]
    threshold = cfg["eval"]["threshold"]

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{epochs}  |  LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, scaler, accumulate_steps=accumulate_steps
        )
        print_metrics(train_metrics, split="Train")

        # Validate
        val_metrics, vis_data = evaluate(model, val_loader, criterion, device, threshold)
        print_metrics(val_metrics, split="Val  ")

        scheduler.step()

        elapsed = time.time() - t0
        print(f"  Epoch time: {elapsed:.1f}s")

        # Tensorboard
        for k in ["loss", "iou", "precision", "recall", "f1"]:
            writer.add_scalars(k, {"train": train_metrics[k], "val": val_metrics[k]}, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        # Visualisations every 5 epochs
        if epoch % 5 == 0 or epoch == epochs:
            save_prediction_grid(
                pre=vis_data["pre"], post=vis_data["post"],
                target=vis_data["mask"], logits=vis_data["logits"],
                save_path=vis_dir, filename=f"epoch_{epoch:03d}_val.png",
            )
            save_confusion_matrix(
                vis_data["cm"], save_path=vis_dir,
                filename=f"epoch_{epoch:03d}_cm.png",
            )

        # Checkpointing
        val_f1 = val_metrics["f1"]
        history.append({
            "epoch":    epoch,
            "train_f1": train_metrics["f1"],
            "val_f1":   val_f1,
            "val_iou":  val_metrics["iou"],
        })

        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}_f1_{val_f1:.4f}.pth")
        save_checkpoint(
            {
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config":      cfg,
            },
            path=ckpt_path,
        )

        if val_f1 > best_f1 + min_delta:
            best_f1 = val_f1
            patience_ctr = 0
            best_path = os.path.join(ckpt_dir, "best_model.pth")
            save_checkpoint(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config":      cfg,
                },
                path=best_path,
            )
            print(f"  *** New best val F1: {best_f1:.4f} ***")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    writer.close()

    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best Val F1: {best_f1:.4f}")
    print(f"Best checkpoint: {os.path.join(ckpt_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()