"""Modül 2: PyTorch U-Net ile Damar, Optik Disk / Cup Segmentasyonu ve CDR Hesabı.

Bu modül; retina damarlarını (DRIVE) ve optik disk/cup bölgelerini (REFUGE)
segmente etmek için sıfırdan PyTorch U-Net mimarisini, BCE+Dice kayıp fonksiyonunu
ve glokom risk değerlendirmesi için Cup-to-Disc Ratio (CDR) hesabını içerir.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """U-Net yapı taşı: (Conv2d -> BatchNorm -> ReLU) x 2."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Damar ve optik disk/cup segmentasyonu için klasik U-Net mimarisi."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: tuple[int, ...] = (64, 128, 256, 512),
    ) -> None:
        super().__init__()
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for feat in features:
            self.encoders.append(DoubleConv(ch, feat))
            ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feat in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2)
            )
            self.decoders.append(DoubleConv(feat * 2, feat))

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []

        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx, (upconv, dec) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)
            skip = skips[idx]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=False
                )
            x = torch.cat((skip, x), dim=1)
            x = dec(x)

        return self.head(x)


class BCEDiceLoss(nn.Module):
    """İkili segmentasyon için BCEWithLogitsLoss + Soft Dice Loss birleşimi.

    Damar segmentasyonu gibi sınıf dengesizliğinin yüksek olduğu problemlerde
    Dice kaybı ince damarların kaybolmasını engeller.
    """

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)

        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


@torch.no_grad()
def dice_score(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """Batch ortalaması Dice benzerlik skorunu hesaplar."""
    preds = (torch.sigmoid(logits) > threshold).float()
    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    score = (2.0 * intersection + smooth) / (
        preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + smooth
    )
    return float(score.mean().item())


def _vertical_diameter(binary_mask: np.ndarray) -> int:
    ys = np.where(binary_mask > 0)[0]
    if ys.size == 0:
        return 0
    return int(ys.max() - ys.min() + 1)


def compute_cdr(
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
) -> dict[str, float | str]:
    """Optik disk ve optik cup maskelerinden Cup-to-Disc Ratio (CDR) hesaplar.

    Klinikte dikey çap oranı (vCDR) glokom taramasında temel göstergedir.

    Returns:
        vertical_cdr, area_cdr ve risk_level ("Normal", "Sınırda", "Yüksek Risk") içeren sözlük.
    """
    disc_bin = (disc_mask > 0).astype(np.uint8)
    cup_bin = (cup_mask > 0).astype(np.uint8)

    disc_v = _vertical_diameter(disc_bin)
    cup_v = _vertical_diameter(cup_bin)
    vertical_cdr = float(cup_v / disc_v) if disc_v > 0 else 0.0

    disc_area = int(disc_bin.sum())
    cup_area = int(cup_bin.sum())
    area_cdr = float(cup_area / disc_area) if disc_area > 0 else 0.0

    if vertical_cdr >= 0.65:
        risk_level = "Yüksek Glokom Riski"
    elif vertical_cdr >= 0.50:
        risk_level = "Sınırda / Takip Gerekli"
    else:
        risk_level = "Normal"

    return {
        "vertical_cdr": round(vertical_cdr, 3),
        "area_cdr": round(area_cdr, 3),
        "risk_level": risk_level,
    }
