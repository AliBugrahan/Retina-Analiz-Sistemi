"""Segmentasyon modelleri için ortak eğitim ve doğrulama fonksiyonları."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ===== Metrikler (sadece göz bölgesinde) =====

@torch.no_grad()
def masked_dice_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    fov: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> tuple[float, float]:
    """Dice ve IoU skorlarını sadece retina (göz) bölgesi içinde hesaplar.

    Görüntünün etrafındaki siyah alan da hesaba katılırsa skor
    olduğundan yüksek çıkar. Bu yüzden fov maskesi ile çarpıyoruz.
    """
    preds = (torch.sigmoid(logits) > threshold).float() * fov
    targets = targets * fov

    preds = preds.flatten(1)
    targets = targets.flatten(1)

    intersection = (preds * targets).sum(dim=1)
    total = preds.sum(dim=1) + targets.sum(dim=1)
    union = total - intersection

    dice = (2 * intersection + smooth) / (total + smooth)
    iou = (intersection + smooth) / (union + smooth)
    return float(dice.mean()), float(iou.mean())


# ===== Bir epoch eğitim =====

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Modeli bir epoch boyunca eğitir, ortalama kaybı döndürür."""
    model.train()
    total_loss = 0.0

    for x, y, fov in loader:
        x, y, fov = x.to(device), y.to(device), fov.to(device)

        # Tahmin ve kayıp (göz dışını "kesin damar değil" kabul ediyoruz,
        # böylece model siyah arka planla vakit kaybetmiyor)
        optimizer.zero_grad()
        logits = model(x).masked_fill(fov == 0, -20.0)
        loss = criterion(logits, y * fov)

        # Geri yayılım ve ağırlık güncelleme
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ===== Doğrulama =====

@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    device: torch.device,
) -> tuple[float, float]:
    """Doğrulama setinde ortalama Dice ve IoU döndürür."""
    model.eval()
    dices, ious = [], []

    for x, y, fov in loader:
        x, y, fov = x.to(device), y.to(device), fov.to(device)

        dice, iou = masked_dice_iou(model(x), y, fov)
        dices.append(dice)
        ious.append(iou)

    return float(np.mean(dices)), float(np.mean(ious))
