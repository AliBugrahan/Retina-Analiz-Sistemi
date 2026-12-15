"""Klasik (derin öğrenmesiz) damar bulma: Frangi filtresi.

U-Net ile karşılaştırma için temel (baseline) yöntem.
Frangi filtresi görüntüdeki tüp şeklindeki (uzun ve ince) yapıları
Hessian matrisinin özdeğerlerine bakarak öne çıkarır.
"""

from __future__ import annotations

import numpy as np
from skimage.filters import frangi


def frangi_response(green_clahe: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Damar olma olasılığına benzer bir harita döndürür (göz içinde 0-1 arası).

    Yeşil kanalda damarlar arka plandan koyu olduğu için black_ridges=True.
    """
    image = green_clahe.astype(np.float32) / 255.0
    response = frangi(image, sigmas=range(1, 5), black_ridges=True)
    response = response * (fov > 0)

    inside = response[fov > 0]
    if inside.max() > 0:
        response = response / np.percentile(inside, 99.5)
    return np.clip(response, 0, 1)


def binary_metrics(pred: np.ndarray, truth: np.ndarray, fov: np.ndarray) -> dict[str, float]:
    """Göz bölgesi içinde Dice, IoU ve duyarlılık (yakalanan damar oranı)."""
    pred = (pred > 0) & (fov > 0)
    truth = (truth > 0) & (fov > 0)

    tp = np.logical_and(pred, truth).sum()
    fp = np.logical_and(pred, ~truth).sum()
    fn = np.logical_and(~pred, truth).sum()

    return {
        "dice": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "iou": tp / (tp + fp + fn + 1e-8),
        "sensitivity": tp / (tp + fn + 1e-8),
    }


def best_threshold(responses: list[np.ndarray], truths: list[np.ndarray], fovs: list[np.ndarray]) -> float:
    """Eğitim görüntülerinde ortalama Dice'ı en yüksek yapan eşiği bulur.

    Eşik doğrulama setinde değil eğitim setinde seçiliyor; böylece
    U-Net ile karşılaştırma adil oluyor (ikisi de doğrulama görüntülerini görmedi).
    """
    candidates = np.linspace(0.02, 0.6, 30)
    scores = [
        np.mean([binary_metrics(r > t, y, f)["dice"] for r, y, f in zip(responses, truths, fovs)])
        for t in candidates
    ]
    return float(candidates[int(np.argmax(scores))])
