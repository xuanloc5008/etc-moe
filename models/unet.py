"""
UNet backbone: shared encoder-decoder for each expert.
Input:  (B, in_ch, H, W)
Output: feature map h_i (B, base_ch*8, H, W)  -- fed to all three branches
        and upsampled skip features for the evidential head decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pad=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=pad,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    """Two-conv residual block with optional projection shortcut."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBnRelu(in_ch, out_ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                         if in_ch != out_ch else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ResBlock(in_ch, out_ch)

    def forward(self, x):
        return self.block(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.block = ResBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # handle odd spatial dims
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                              align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


# ---------------------------------------------------------------------------
# UNet
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """
    Encoder-decoder U-Net.

    Attributes
    ----------
    base_ch : int
        Base channel multiplier.  Channels at each level:
        [base_ch, 2*bc, 4*bc, 8*bc, 16*bc].
    in_ch : int
        Input image channels (1 for grey-scale MRI).
    out_ch : int
        K segmentation classes (output of final head).

    Outputs
    -------
    seg_logits : (B, K, H, W)   raw segmentation logits (before softmax)
    h          : (B, 8*base_ch, H, W)  bottleneck feature map for branches
    skips      : list of encoder skip tensors (for external use if needed)
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 4, base_ch: int = 32):
        super().__init__()
        b = base_ch

        # Encoder
        self.enc0 = ResBlock(in_ch, b)          # (B,  b, H,   W)
        self.enc1 = DownBlock(b,    b*2)         # (B, 2b, H/2, W/2)
        self.enc2 = DownBlock(b*2,  b*4)         # (B, 4b, H/4, W/4)
        self.enc3 = DownBlock(b*4,  b*8)         # (B, 8b, H/8, W/8)

        # Bottleneck
        self.bottleneck = DownBlock(b*8, b*16)   # (B,16b, H/16,W/16)

        # Decoder
        self.dec3 = UpBlock(b*16, b*8,  b*8)
        self.dec2 = UpBlock(b*8,  b*4,  b*4)
        self.dec1 = UpBlock(b*4,  b*2,  b*2)
        self.dec0 = UpBlock(b*2,  b,    b)

        # Segmentation head (produces seg_logits)
        self.seg_head = nn.Conv2d(b, out_ch, 1)

        # Feature channel count exposed for external branches
        self.feature_ch = b          # dec0 output channels

    def forward(self, x):
        # ---- Encoder ----
        s0 = self.enc0(x)            # (B,  b, H,   W)
        s1 = self.enc1(s0)           # (B, 2b, H/2, W/2)
        s2 = self.enc2(s1)           # (B, 4b, H/4, W/4)
        s3 = self.enc3(s2)           # (B, 8b, H/8, W/8)
        bn = self.bottleneck(s3)     # (B,16b, H/16,W/16)

        # ---- Decoder ----
        d3 = self.dec3(bn, s3)       # (B, 8b, H/8, W/8)
        d2 = self.dec2(d3, s2)       # (B, 4b, H/4, W/4)
        d1 = self.dec1(d2, s1)       # (B, 2b, H/2, W/2)
        h  = self.dec0(d1, s0)       # (B,  b, H,   W)  ← shared feature map

        seg_logits = self.seg_head(h)   # (B, K, H, W)

        skips = [s0, s1, s2, s3]
        return seg_logits, h, skips
