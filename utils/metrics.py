"""
Metrics for binary change detection.
All metrics are computed for the Change class (label = 1).
"""

import numpy as np
import torch


class MetricTracker:
    """
    Accumulates TP / FP / FN / TN counts across batches,
    then computes IoU, Precision, Recall, F1 at epoch end.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits  : (B, 1, H, W) raw logits
        targets : (B, H, W)    binary int mask (0 or 1)
        """
        preds   = (torch.sigmoid(logits).squeeze(1) >= self.threshold).long()
        targets = targets.long()

        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()

    def compute(self) -> dict:
        eps = 1e-7
        precision = self.tp / (self.tp + self.fp + eps)
        recall    = self.tp / (self.tp + self.fn + eps)
        f1        = 2 * precision * recall / (precision + recall + eps)
        iou       = self.tp / (self.tp + self.fp + self.fn + eps)

        return {
            "iou":       iou,
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
            "tp":        self.tp,
            "fp":        self.fp,
            "fn":        self.fn,
            "tn":        self.tn,
        }

    def confusion_matrix(self) -> np.ndarray:
        """Returns 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
        return np.array([[self.tn, self.fp], [self.fn, self.tp]])


def print_metrics(metrics: dict, split: str = ""):
    prefix = f"[{split}] " if split else ""
    print(
        f"{prefix}"
        f"IoU: {metrics['iou']:.4f}  "
        f"Precision: {metrics['precision']:.4f}  "
        f"Recall: {metrics['recall']:.4f}  "
        f"F1: {metrics['f1']:.4f}"
    )
