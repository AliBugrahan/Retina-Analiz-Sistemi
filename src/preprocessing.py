"""Klasik görüntü işleme tabanlı fundus (göz dibi) ön işleme hattı.

Bu modül; derin öğrenme modellerine geçmeden önce retina görüntülerindeki
siyah kenarlıkları temizlemek, aydınlatma dengesizliğini gidermek ve
damar/lezyon kontrastını artırmak için kullanılan temel OpenCV adımlarını içerir.
"""

from __future__ import annotations

import cv2
import numpy as np


def circular_crop(
    image: np.ndarray,
    threshold: int = 10,
    apply_mask: bool = True,
    mask_radius_ratio: float = 0.98,
) -> np.ndarray:
    """Fundus görüntüsünün etrafındaki siyah kenarlıkları kırpar.

    Args:
        image: RGB veya BGR formatında (H, W, 3) görüntü.
        threshold: Arka plan siyahlığını ayırmak için parlaklık eşiği.
        apply_mask: Kırpma sonrası köşe artifaktlarını temizlemek için dairesel maske uygular.
        mask_radius_ratio: Dairesel maskenin yarıçap oranı (0.0 - 1.0).

    Returns:
        Kenarlıkları temizlenmiş kırpılmış görüntü.
    """
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    mask = gray > threshold
    if not np.any(mask):
        return image

    coords = np.argwhere(mask)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    cropped = image[y_min:y_max, x_min:x_max]

    if not apply_mask:
        return cropped

    h, w = cropped.shape[:2]
    center = (w // 2, h // 2)
    radius = int(min(center) * mask_radius_ratio)
    circle_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_mask, center, radius, 255, -1)

    if cropped.ndim == 2:
        return cv2.bitwise_and(cropped, cropped, mask=circle_mask)
    return cv2.bitwise_and(cropped, cropped, mask=circle_mask)


def extract_green_channel(image: np.ndarray) -> np.ndarray:
    """RGB fundus görüntüsünden yeşil (G) kanalı ayırır.

    Retina damarları ve kanamalar yeşil kanalda en yüksek kontrasta sahiptir;
    kırmızı kanal genelde aşırı doymuş, mavi kanal ise gürültülüdür.
    """
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Yeşil kanal ayrıştırması için 3 kanallı RGB görüntü gerekir.")
    return image[:, :, 1]


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) uygular.

    Tek kanallı (örn. yeşil kanal) görüntülerde doğrudan, 3 kanallı RGB
    görüntülerde ise renk tonunu bozmamak için LAB uzayının L (parlaklık)
    kanalında uygulanır.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if image.ndim == 2:
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


def ben_graham_illumination_norm(
    image: np.ndarray,
    sigma_ratio: float = 0.03,
) -> np.ndarray:
    """Ben Graham yöntemiyle lokal ışık/aydınlatma dengesizliğini düzeltir.

    Görüntüden kendi bulanıklaştırılmış (düşük frekanslı aydınlatma bileşeni)
    halini çıkararak yüksek frekanslı yapıları (damarlar, mikroanevrizmalar,
    eksüdalar) öne çıkarır.
    """
    sigma = max(1.0, min(image.shape[:2]) * sigma_ratio)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.addWeighted(image, 4.0, blurred, -4.0, 128.0)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def preprocess_fundus(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
    mode: str = "clahe_rgb",
    clip_limit: float = 2.0,
) -> dict[str, np.ndarray]:
    """Tam ön işleme hattını çalıştırır ve ara adımları sözlük olarak döndürür.

    Args:
        image_rgb: RGB formatında ham fundus görüntüsü.
        target_size: Çıktı boyutu (width, height).
        mode: Nihai çıktı modu:
            - "clahe_rgb": Dairesel kırpma + boyutlandırma + LAB-CLAHE
            - "green_clahe": Dairesel kırpma + boyutlandırma + Yeşil Kanal + CLAHE
            - "ben_graham": Dairesel kırpma + boyutlandırma + Ben Graham ışık dengeleme
        clip_limit: CLAHE kontrast sınırlama eşiği.

    Returns:
        Ara adımları ve nihai çıktıyı ("final") içeren sözlük.
    """
    cropped = circular_crop(image_rgb)
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)

    green = extract_green_channel(resized)
    green_clahe = apply_clahe(green, clip_limit=clip_limit)
    clahe_rgb = apply_clahe(resized, clip_limit=clip_limit)
    ben_graham = ben_graham_illumination_norm(resized)

    outputs = {
        "raw": image_rgb,
        "cropped_resized": resized,
        "green_channel": green,
        "green_clahe": green_clahe,
        "clahe_rgb": clahe_rgb,
        "ben_graham": ben_graham,
    }

    if mode not in ("clahe_rgb", "green_clahe", "ben_graham"):
        raise ValueError(f"Desteklenmeyen mod: {mode}")

    outputs["final"] = outputs[mode]
    return outputs
