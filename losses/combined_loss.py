"""
Combined loss for binary change detection under heavy class imbalance.

  total_loss = dice_loss + focal_loss

- Dice loss   : directly optimises the overlap (IoU proxy), robust to imbalance.
- Focal loss  : down-weights easy negatives, focuses learning on hard examples.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, 1, H, W) raw logits
        targets : (B, H, W)    binary int mask
        """
        probs = torch.sigmoid(logits).squeeze(1)          # B H W
        targets = targets.float()

        intersection = (probs * targets).sum(dim=(1, 2))
        union        = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        """
        alpha : weight for the positive class (change). Higher value
                compensates for fewer positive pixels.
        gamma : focusing parameter. gamma=0 reduces to BCE.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        # logits : B 1 H W  -> squeeze to B H W
        logits  = logits.squeeze(1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t   = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal = alpha_t * (1 - p_t) ** self.gamma * bce
        return focal.mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        focal_weight: float = 1.0,
        focal_alpha: float  = 0.75,
        focal_gamma: float  = 2.0,
        dice_smooth: float  = 1.0,
    ):
        super().__init__()
        self.dice_weight  = dice_weight
        self.focal_weight = focal_weight
        self.dice  = DiceLoss(smooth=dice_smooth)
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        d = self.dice(logits, targets)
        f = self.focal(logits, targets)
        total = self.dice_weight * d + self.focal_weight * f
        return total, d.item(), f.item()
