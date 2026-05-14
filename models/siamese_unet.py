"""
Siamese U-Net with ResNet-34 encoder for EO-SAR binary change detection.

Architecture:
  - Two weight-sharing encoders (ResNet-34, pretrained on ImageNet)
    with first conv adapted to accept 4-channel input (EO + SAR).
  - Difference features computed at every encoder stage.
  - Standard U-Net decoder with skip connections from difference features.
  - Sigmoid binary output head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    """Upsample + skip connection + two ConvBnRelu blocks."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch // 2 + skip_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # Align sizes (handles odd dimensions)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Encoder (ResNet-34 backbone, adapted for 4-channel input)
# ---------------------------------------------------------------------------

class ResNetEncoder(nn.Module):
    """
    ResNet-34 encoder returning feature maps at 5 scales.
    The stem conv is replaced to accept `in_channels` instead of 3.
    """

    def __init__(self, in_channels: int = 4, pretrained: bool = True):
        super().__init__()
        base = models.resnet34(
            weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Replace first conv to handle arbitrary in_channels
        old_conv = base.conv1
        self.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        # Copy RGB weights; initialise extra channels with mean of RGB weights
        with torch.no_grad():
            self.conv1.weight[:, :3] = old_conv.weight
            if in_channels > 3:
                self.conv1.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(
                    -1, in_channels - 3, -1, -1
                )

        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1   # 64  ch, stride 4
        self.layer2  = base.layer2   # 128 ch, stride 8
        self.layer3  = base.layer3   # 256 ch, stride 16
        self.layer4  = base.layer4   # 512 ch, stride 32

    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))   # /2
        x1 = self.layer1(self.maxpool(x0))         # /4
        x2 = self.layer2(x1)                       # /8
        x3 = self.layer3(x2)                       # /16
        x4 = self.layer4(x3)                       # /32
        return x0, x1, x2, x3, x4


# ---------------------------------------------------------------------------
# Attention Gate (optional but helps focus on changed regions)
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# ---------------------------------------------------------------------------
# Siamese U-Net
# ---------------------------------------------------------------------------

class SiameseUNet(nn.Module):
    """
    Siamese U-Net for binary change detection.

    Inputs : pre_img  (B, 4, H, W)  — EO(3ch) + SAR(1ch) pre-event
             post_img (B, 4, H, W)  — EO(3ch) + SAR(1ch) post-event
    Output : logits   (B, 1, H, W)  — raw logits (apply sigmoid for prob)
    """

    def __init__(self, in_channels: int = 4, pretrained: bool = True):
        super().__init__()

        # Shared encoder
        self.encoder = ResNetEncoder(in_channels=in_channels, pretrained=pretrained)

        # Channel sizes at each scale:
        #   d0: 64ch  d1: 64ch  d2: 128ch  d3: 256ch  d4/bottleneck: 512ch
        #
        # Attention gates operate BEFORE upsampling, so F_g matches the
        # decoder tensor at that stage (pre-up), and F_l matches the diff skip.
        #
        #   att4: g=bottleneck output (512ch),  skip=d3 (256ch)
        #   att3: g=dec4 output      (256ch),  skip=d2 (128ch)
        #   att2: g=dec3 output      (128ch),  skip=d1  (64ch)
        #   att1: g=dec2 output       (64ch),  skip=d0  (64ch)

        # Bottleneck fusion (difference at deepest level)
        self.bottleneck = nn.Sequential(
            ConvBnRelu(512, 512),
            ConvBnRelu(512, 512),
        )

        # Attention gates: F_g = decoder input channels, F_l = diff skip channels
        self.att4 = AttentionGate(F_g=512, F_l=256, F_int=256)
        self.att3 = AttentionGate(F_g=256, F_l=128, F_int=128)
        self.att2 = AttentionGate(F_g=128, F_l=64,  F_int=64)
        self.att1 = AttentionGate(F_g=64,  F_l=64,  F_int=32)

        # Decoder blocks
        self.dec4 = DecoderBlock(in_ch=512, skip_ch=256, out_ch=256)
        self.dec3 = DecoderBlock(in_ch=256, skip_ch=128, out_ch=128)
        self.dec2 = DecoderBlock(in_ch=128, skip_ch=64,  out_ch=64)
        self.dec1 = DecoderBlock(in_ch=64,  skip_ch=64,  out_ch=32)

        # Final upsampling to input resolution
        self.final_up   = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            ConvBnRelu(16, 16),
            nn.Conv2d(16, 1, kernel_size=1),
        )

        # Dropout for regularisation
        self.dropout = nn.Dropout2d(p=0.2)

    @staticmethod
    def _diff(a, b):
        """Absolute difference of two feature maps."""
        return torch.abs(a - b)

    def forward(self, pre, post):
        # Encode both branches (shared weights)
        p0, p1, p2, p3, p4 = self.encoder(pre)
        q0, q1, q2, q3, q4 = self.encoder(post)

        # Difference features at each scale
        d0 = self._diff(p0, q0)   # 64  ch
        d1 = self._diff(p1, q1)   # 64  ch
        d2 = self._diff(p2, q2)   # 128 ch
        d3 = self._diff(p3, q3)   # 256 ch
        d4 = self._diff(p4, q4)   # 512 ch  (bottleneck)

        # Bottleneck
        x = self.bottleneck(d4)   # 512 ch
        x = self.dropout(x)

        # Decode with attention-gated skip connections.
        # Gate signal `g` is the current decoder tensor (pre-upsampling);
        # the attention gate refines the diff skip before it enters DecoderBlock.
        skip3 = self.att4(x,  d3)   # g=512ch, skip=d3 256ch -> refined 256ch
        x = self.dec4(x, skip3)      # 512 -> 256ch

        skip2 = self.att3(x, d2)    # g=256ch, skip=d2 128ch -> refined 128ch
        x = self.dec3(x, skip2)      # 256 -> 128ch

        skip1 = self.att2(x, d1)    # g=128ch, skip=d1  64ch -> refined  64ch
        x = self.dec2(x, skip1)      # 128 ->  64ch

        skip0 = self.att1(x, d0)    # g= 64ch, skip=d0  64ch -> refined  64ch
        x = self.dec1(x, skip0)      #  64 ->  32ch

        x = self.final_up(x)
        logits = self.final_conv(x)   # B 1 H W

        return logits


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = SiameseUNet(in_channels=4, pretrained=False)
    pre  = torch.randn(2, 4, 256, 256)
    post = torch.randn(2, 4, 256, 256)
    out  = model(pre, post)
    print("Output shape:", out.shape)   # Expected: (2, 1, 256, 256)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params / 1e6:.2f} M")