"""Diyabetik retinopati (regresyon) modeli için eğitim ve tahmin fonksiyonları."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ===== Bir epoch eğitim =====

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Modeli bir epoch eğitir, ortalama kaybı döndürür.

    Karışık hassasiyet (AMP) kullanıyoruz: GPU'da yaklaşık 2 kat hızlı,
    bellek kullanımı daha az, sonuçlar aynı kalitede.
    """
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Tahmin ve kayıp
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(x).squeeze(1)
            loss = criterion(preds, y)

        # Geri yayılım ve ağırlık güncelleme
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


# ===== Tahmin =====

@torch.no_grad()
def predict(
    model: nn.Module,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Tüm veri için sürekli (0-4 arası) tahminleri ve gerçek etiketleri döndürür."""
    model.eval()
    all_preds, all_labels = [], []

    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(x).squeeze(1)

        all_preds.append(preds.float().cpu().numpy())
        all_labels.append(y.numpy())

    preds = np.clip(np.concatenate(all_preds), 0.0, 4.0)
    return preds, np.concatenate(all_labels).astype(np.int64)
