"""APTOS 2019 (diyabetik retinopati) verisini hazırlayan ve okuyan yardımcılar.

Orijinal görüntüler çok büyük (bazıları 3000x2000 piksel, toplam ~8 GB).
Bu yüzden hepsini BİR KERE ön işleyip küçük boyutta tek bir .npy dosyasına
kaydediyoruz. Sonraki oturumlarda indirme ve ön işleme yapılmadan
doğrudan bu dosyadan okunur.
"""

from __future__ import annotations

import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import ben_graham_illumination_norm, circular_crop

# ImageNet ortalama / standart sapma (EfficientNet bu değerlerle eğitildi)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ===== Ön işleme (eğitim ve demo için ortak) =====

def preprocess_for_dr(image_rgb: np.ndarray, size: int = 384, remask: bool = False) -> np.ndarray:
    """Kenar kırpma -> boyutlandırma -> Ben Graham ışık dengeleme.

    remask=True (v2): Ben Graham işlemi göz sınırında parlak bir halka bırakır.
    Orijinal yöntemdeki gibi, işlemden sonra yarıçapın %90'ı dışını
    nötr griye (128) boyayarak bu halkayı siliyoruz.

    Demo arayüzü de bu fonksiyonu aynı ayarlarla kullanmalı, yoksa model
    eğitimde gördüğünden farklı bir görüntüyle karşılaşır.
    """
    cropped = circular_crop(image_rgb)
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    normalized = ben_graham_illumination_norm(resized)

    if remask:
        # Maskeyi kırpılmış görüntünün kendi boyutunda çiziyoruz: kırpılan alan
        # kare değilse daire boyutlandırmadan sonra elipse dönüşür, maske de onu izlemeli.
        h, w = cropped.shape[:2]
        circle = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(circle, (w // 2, h // 2), int(min(w // 2, h // 2) * 0.98 * 0.9), 1, -1)
        circle = cv2.resize(circle, (size, size), interpolation=cv2.INTER_NEAREST)
        normalized[circle == 0] = 128
    return normalized


def to_model_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """uint8 RGB görüntüyü ImageNet normalizasyonlu (3, H, W) tensöre çevirir."""
    img = image_rgb.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1).copy())


# ===== Önbellek (cache) oluşturma =====

def _load_and_preprocess(args: tuple[str, int, bool]) -> np.ndarray:
    path, size, remask = args
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV BGR okur, RGB'ye çeviriyoruz
    return preprocess_for_dr(rgb, size=size, remask=remask)


def build_cache(
    image_dir: str | Path,
    id_codes: list[str],
    labels: list[int],
    cache_path: str | Path,
    size: int = 384,
    workers: int = 2,
    remask: bool = False,
) -> None:
    """Tüm görüntüleri ön işleyip tek bir .npy dosyasına kaydeder."""
    image_dir = Path(image_dir)
    jobs = [(str(image_dir / f"{code}.png"), size, remask) for code in id_codes]

    images = np.zeros((len(jobs), size, size, 3), dtype=np.uint8)
    with Pool(workers) as pool:
        for i, img in enumerate(pool.imap(_load_and_preprocess, jobs, chunksize=8)):
            images[i] = img
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} görüntü hazırlandı")

    np.save(cache_path, images)
    np.save(str(cache_path).replace(".npy", "_labels.npy"), np.array(labels, dtype=np.int64))


def load_cache(cache_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    images = np.load(cache_path)
    labels = np.load(str(cache_path).replace(".npy", "_labels.npy"))
    return images, labels


# ===== Augmentation =====

def augment(image: np.ndarray) -> np.ndarray:
    """Çevirme, döndürme ve hafif parlaklık değişimi.

    Fundus fotoğrafının hangi yöne baktığı teşhisi değiştirmez,
    bu yüzden döndürme ve çevirme güvenli.
    """
    if random.random() < 0.5:
        image = image[:, ::-1]
    if random.random() < 0.5:
        image = image[::-1]

    angle = random.uniform(0, 360)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    image = cv2.warpAffine(
        np.ascontiguousarray(image), matrix, (w, h),
        flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128),
    )

    alpha = random.uniform(0.9, 1.1)
    beta = random.uniform(-10, 10)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


# ===== PyTorch Dataset =====

class DRDataset(Dataset):
    """Ön işlenmiş APTOS görüntüleri + 0-4 arası derece etiketi."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = True) -> None:
        self.images = images
        self.labels = labels
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = self.images[idx]
        if self.train:
            image = augment(image)

        x = to_model_tensor(image)
        y = torch.tensor(float(self.labels[idx]))
        return x, y
