"""DRIVE veri setini okuyan ve U-Net eğitimine hazırlayan yardımcılar.

Ön işleme, arayüzdeki (pipeline.py) ile birebir aynıdır:
siyah kenarları kırp -> dairesel maske -> 512x512 -> yeşil kanal -> CLAHE.
Böylece model eğitimde ne gördüyse demoda da aynısını görür.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.preprocessing import apply_clahe, extract_green_channel


# ===== Dosya okuma =====

def read_image(path: str | Path, gray: bool = False) -> np.ndarray:
    """Görüntüyü numpy dizisi olarak okur (renkliyse RGB, gray=True ise tek kanal).

    DRIVE maskeleri .gif formatında. OpenCV gif okuyamadığı için
    tüm dosyaları PIL ile okuyoruz. PIL zaten RGB verir, BGR derdi yok.
    """
    with Image.open(path) as img:
        return np.array(img.convert("L" if gray else "RGB"))


def find_drive_pairs(root: str | Path) -> list[dict[str, Path]]:
    """DRIVE eğitim klasöründeki (görüntü, damar etiketi, göz maskesi) üçlülerini bulur.

    Kaggle sürümünde sadece 'training' klasöründe damar etiketi (1st_manual) var.
    Dosya adları: 21_training.tif, 21_manual1.gif, 21_training_mask.gif
    """
    root = Path(root)
    images = sorted(root.rglob("*_training.tif"))
    if not images:
        raise FileNotFoundError(f"{root} altında *_training.tif bulunamadı.")

    pairs = []
    for img_path in images:
        image_id = img_path.name.split("_")[0]  # "21"

        manual = list(root.rglob(f"{image_id}_manual1.gif"))
        fov = list(root.rglob(f"{image_id}_training_mask.gif"))
        if not manual or not fov:
            continue

        pairs.append({"image": img_path, "vessel": manual[0], "fov": fov[0]})

    return pairs


# ===== Ön işleme (pipeline ile aynı) =====

def preprocess_sample(
    image_rgb: np.ndarray,
    vessel: np.ndarray,
    fov: np.ndarray,
    size: int = 512,
    threshold: int = 10,
    mask_radius_ratio: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Görüntüyü ve iki maskeyi aynı şekilde kırpıp boyutlandırır.

    circular_crop ile aynı mantık, tek farkı kırpma kutusunun
    maskelere de uygulanması (yoksa görüntü ile etiket kayardı).
    """
    # Siyah kenarları kırp (preprocessing.circular_crop ile aynı eşik)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray > threshold)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1

    image_rgb = image_rgb[y0:y1, x0:x1]
    vessel = vessel[y0:y1, x0:x1]
    fov = fov[y0:y1, x0:x1]

    # Dairesel maske (köşelerdeki artıkları temizler)
    h, w = image_rgb.shape[:2]
    circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle, (w // 2, h // 2), int(min(w // 2, h // 2) * mask_radius_ratio), 255, -1)
    image_rgb = cv2.bitwise_and(image_rgb, image_rgb, mask=circle)
    fov = cv2.bitwise_and(fov, fov, mask=circle)

    # 512x512'ye getir (maskelerde INTER_NEAREST: 0/1 değerleri bozulmasın)
    image_rgb = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA)
    vessel = cv2.resize(vessel, (size, size), interpolation=cv2.INTER_NEAREST)
    fov = cv2.resize(fov, (size, size), interpolation=cv2.INTER_NEAREST)

    # Yeşil kanal + CLAHE
    green_clahe = apply_clahe(extract_green_channel(image_rgb))

    vessel = (vessel > 127).astype(np.float32)
    fov = (fov > 127).astype(np.float32)
    return green_clahe, vessel, fov


# ===== Augmentation =====

def augment(
    image: np.ndarray,
    vessel: np.ndarray,
    fov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rastgele çevirme, döndürme ve parlaklık değişimi.

    20 görüntü çok az; her epoch'ta farklı versiyonlarını göstererek
    modelin ezberlemesini (overfitting) zorlaştırıyoruz.
    """
    # Yatay / dikey çevirme
    if random.random() < 0.5:
        image, vessel, fov = image[:, ::-1], vessel[:, ::-1], fov[:, ::-1]
    if random.random() < 0.5:
        image, vessel, fov = image[::-1], vessel[::-1], fov[::-1]

    # -30..+30 derece döndürme
    angle = random.uniform(-30, 30)
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (w, h), flags=cv2.INTER_LINEAR)
    vessel = cv2.warpAffine(np.ascontiguousarray(vessel), matrix, (w, h), flags=cv2.INTER_NEAREST)
    fov = cv2.warpAffine(np.ascontiguousarray(fov), matrix, (w, h), flags=cv2.INTER_NEAREST)

    # Hafif parlaklık / kontrast oynaması
    alpha = random.uniform(0.9, 1.1)
    beta = random.uniform(-15, 15)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    return image, vessel, fov


def random_crop(
    image: np.ndarray,
    vessel: np.ndarray,
    fov: np.ndarray,
    crop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Görüntüden rastgele bir kare parça (patch) keser."""
    h, w = image.shape
    y = random.randint(0, h - crop)
    x = random.randint(0, w - crop)
    return (
        image[y:y + crop, x:x + crop],
        vessel[y:y + crop, x:x + crop],
        fov[y:y + crop, x:x + crop],
    )


# ===== PyTorch Dataset =====

class DriveVesselDataset(Dataset):
    """DRIVE damar segmentasyonu veri seti.

    Eğitimde: her görüntüden epoch başına birkaç rastgele parça (patch) üretir.
    Doğrulamada: görüntünün tamamını (512x512) olduğu gibi verir.

    Her örnek (girdi, damar_maskesi, göz_maskesi) döndürür.
    Göz maskesi, Dice skorunu sadece retina bölgesinde hesaplamak için.
    """

    def __init__(
        self,
        pairs: list[dict[str, Path]],
        train: bool = True,
        size: int = 512,
        patch_size: int = 256,
        patches_per_image: int = 16,
    ) -> None:
        self.train = train
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image if train else 1

        # 20 görüntü küçük; hepsini bir kere ön işleyip bellekte tutuyoruz
        self.samples = []
        for p in pairs:
            img = read_image(p["image"])
            vessel = read_image(p["vessel"], gray=True)
            fov = read_image(p["fov"], gray=True)
            self.samples.append(preprocess_sample(img, vessel, fov, size=size))

    def __len__(self) -> int:
        return len(self.samples) * self.patches_per_image

    def __getitem__(self, idx: int):
        image, vessel, fov = self.samples[idx % len(self.samples)]

        if self.train:
            image, vessel, fov = augment(image, vessel, fov)
            image, vessel, fov = random_crop(image, vessel, fov, self.patch_size)

        # Pipeline ile aynı: sadece 255'e bölme
        x = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(np.ascontiguousarray(vessel)).float().unsqueeze(0)
        m = torch.from_numpy(np.ascontiguousarray(fov)).float().unsqueeze(0)
        return x, y, m
