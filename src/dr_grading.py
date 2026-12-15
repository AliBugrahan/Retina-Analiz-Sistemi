"""Modül 3: Diyabetik Retinopati (DR) Derecelendirme (0-4) — Regresyon + QWK.

APTOS 2019 / EyePACS gibi 0-4 arası sıralı (ordinal) hastalık derecelendirme
görevlerinde düz sınıflandırma yerine regresyon + eşik optimizasyonu
kullanılarak Quadratic Weighted Kappa (QWK) skoru eniyilenir.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

DR_LABELS: dict[int, str] = {
    0: "0 - Sağlıklı (No DR)",
    1: "1 - Hafif (Mild)",
    2: "2 - Orta (Moderate)",
    3: "3 - Şiddetli (Severe)",
    4: "4 - Proliferatif (Proliferative DR)",
}


def build_dr_model(
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    regression: bool = True,
) -> nn.Module:
    """Transfer learning tabanlı DR derecelendirme modeli oluşturur."""
    num_classes = 1 if regression else 5

    try:
        import timm

        return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
    except ImportError:
        from torchvision import models

        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model


def apply_thresholds(
    preds: np.ndarray,
    thresholds: tuple[float, float, float, float] = (0.5, 1.5, 2.5, 3.5),
) -> np.ndarray:
    """Sürekli regresyon çıktılarını 0, 1, 2, 3, 4 sınıflarına dönüştürür."""
    t0, t1, t2, t3 = thresholds
    classes = np.zeros_like(preds, dtype=np.int64)
    classes[(preds >= t0) & (preds < t1)] = 1
    classes[(preds >= t1) & (preds < t2)] = 2
    classes[(preds >= t2) & (preds < t3)] = 3
    classes[preds >= t3] = 4
    return classes


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred_classes: np.ndarray) -> float:
    """Sıralı sınıflandırma için Quadratic Weighted Kappa (QWK) hesaplar."""
    return float(cohen_kappa_score(y_true, y_pred_classes, weights="quadratic"))


def optimize_thresholds(
    y_true: np.ndarray,
    y_pred_continuous: np.ndarray,
    init_thresholds: tuple[float, float, float, float] = (0.5, 1.5, 2.5, 3.5),
) -> tuple[float, float, float, float]:
    """Doğrulama setinde QWK skorunu maksimize eden 4 eşik değerini bulur."""

    def loss_fn(thresh: np.ndarray) -> float:
        sorted_thresh = np.sort(thresh)
        preds_cls = apply_thresholds(y_pred_continuous, tuple(sorted_thresh))  # type: ignore[arg-type]
        return -quadratic_weighted_kappa(y_true, preds_cls)

    res = minimize(loss_fn, x0=np.array(init_thresholds), method="Nelder-Mead")
    best = tuple(float(v) for v in np.sort(res.x))
    return best  # type: ignore[return-value]
