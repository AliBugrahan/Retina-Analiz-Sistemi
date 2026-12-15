"""Optik disk / cup segmentasyonu için eğitim, değerlendirme ve son işleme."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.segmentation import BCEDiceLoss, compute_cdr


# ===== Kayıp: disk ve cup için ayrı ayrı, sonra ortalama =====

class DiscCupLoss(nn.Module):
    """Her kanala ayrı BCE+Dice uygular.

    Tek bir Dice'ta birleştirseydik büyük disk küçük cup'ı bastırırdı;
    ayrı hesaplayınca cup da eşit ağırlık alıyor.
    """

    def __init__(self) -> None:
        super().__init__()
        self.loss = BCEDiceLoss(bce_weight=0.5)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        disc_loss = self.loss(logits[:, 0:1], targets[:, 0:1])
        cup_loss = self.loss(logits[:, 1:2], targets[:, 1:2])
        return (disc_loss + cup_loss) / 2


# ===== Bir epoch eğitim =====

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Modeli bir epoch eğitir, ortalama kaybı döndürür (AMP ile)."""
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Tahmin ve kayıp
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = criterion(model(x), y)

        # Geri yayılım ve ağırlık güncelleme
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


# ===== Son işleme =====

def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Maskedeki en büyük bağlı bölgeyi tutar, küçük dağınık lekeleri siler."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask.astype(np.uint8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)


def postprocess(probs: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(2, H, W) olasılıklardan temiz disk ve cup maskeleri üretir.

    Disk ve cup tek parça olmalı, cup da diskin içinde kalmalı.
    """
    disc = keep_largest_component(probs[0] > threshold)
    cup = keep_largest_component((probs[1] > threshold) & (disc > 0))
    return disc, cup


def dice(pred: np.ndarray, truth: np.ndarray, smooth: float = 1e-6) -> float:
    inter = np.logical_and(pred > 0, truth > 0).sum()
    return float((2 * inter + smooth) / ((pred > 0).sum() + (truth > 0).sum() + smooth))


# ===== Değerlendirme =====

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> dict[str, float]:
    """Disk Dice, cup Dice ve dikey CDR hatasını (gerçek vs. tahmin) hesaplar."""
    model.eval()
    disc_dices, cup_dices, cdr_errors = [], [], []

    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(x.to(device))).float().cpu().numpy()
        y = y.numpy()

        for p, t in zip(probs, y):
            disc, cup = postprocess(p)
            disc_dices.append(dice(disc, t[0]))
            cup_dices.append(dice(cup, t[1]))

            pred_cdr = compute_cdr(disc, cup)["vertical_cdr"]
            true_cdr = compute_cdr(t[0], t[1])["vertical_cdr"]
            cdr_errors.append(abs(pred_cdr - true_cdr))

    return {
        "disc_dice": float(np.mean(disc_dices)),
        "cup_dice": float(np.mean(cup_dices)),
        "cdr_mae": float(np.mean(cdr_errors)),
    }
