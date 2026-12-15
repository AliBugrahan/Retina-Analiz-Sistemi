"""REFUGE (glokom) verisi: optik disk ve optik cup segmentasyonu için hazırlık.

REFUGE maskelerinde piksel değerleri:
    0   -> optik cup (siyah)
    128 -> optik disk halkası (gri)
    255 -> arka plan (beyaz)
Bazı kopyalarda bunun yerine 0 = arka plan, 1 = disk, 2 = cup kullanılır;
read_disc_cup_mask ikisini de tanır.

APTOS'taki gibi görüntüler bir kere ön işlenip tek dosyaya kaydedilir.
"""

from __future__ import annotations

import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.preprocessing import apply_clahe

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_EXTS = {".bmp", ".png", ".tif", ".tiff"}
MASK_FOLDER_WORDS = ("mask", "gt", "annotation", "label")


# ===== Dosyaları bulma =====

def _is_mask_path(path: Path) -> bool:
    folders = "/".join(p.lower() for p in path.parts[:-1])
    return any(word in folders for word in MASK_FOLDER_WORDS)


def find_refuge_pairs(root: str | Path) -> list[dict[str, Path]]:
    """Klasördeki (görüntü, maske) çiftlerini dosya adına göre eşleştirir.

    Maskeler adında 'mask', 'gt' vb. geçen klasörlerde, görüntüler diğerlerinde aranır.
    Aynı ada sahip dosyalar (ör. g0001.jpg ve g0001.bmp) eşleştirilir.
    """
    root = Path(root)
    all_files = [p for p in root.rglob("*") if p.is_file()]

    masks = {
        p.stem.lower(): p for p in all_files
        if _is_mask_path(p) and p.suffix.lower() in MASK_EXTS
    }
    pairs, seen = [], set()
    for p in sorted(all_files):
        if _is_mask_path(p) or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if "illustration" in str(p.parent).lower():  # üzerine çizim yapılmış kopyalar
            continue
        stem = p.stem.lower()
        mask = masks.get(stem)
        if mask is not None and stem not in seen:
            pairs.append({"image": p, "mask": mask})
            seen.add(stem)

    if not pairs:
        raise FileNotFoundError(f"{root} altında eşleşen görüntü/maske bulunamadı.")
    return pairs


def read_disc_cup_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Maske dosyasından ayrı ayrı disk ve cup maskeleri (0/1) üretir.

    Disk maskesi cup'ı da içerir (cup, diskin içindeki çukur).
    """
    with Image.open(path) as img:
        mask = np.array(img.convert("L"))

    if mask.max() <= 2:  # 0 = arka plan, 1 = disk, 2 = cup formatı
        disc = mask >= 1
        cup = mask == 2
    else:                # REFUGE formatı: 0 = cup, 128 = disk, 255 = arka plan
        disc = mask < 200
        cup = mask < 64
    return disc.astype(np.uint8), cup.astype(np.uint8)


# ===== Ön işleme (demo ile aynı: kırp -> 512 -> LAB-CLAHE) =====

def preprocess_refuge_sample(
    image_rgb: np.ndarray,
    disc: np.ndarray,
    cup: np.ndarray,
    size: int = 512,
    threshold: int = 10,
    clahe: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Görüntü ve iki maskeyi aynı kutudan kırpıp 512x512'ye getirir.

    clahe=False ise görüntü ham (renkli) bırakılır; CLAHE eğitim sırasında,
    renk augmentation'ından SONRA uygulanır (v2).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray > threshold)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    image_rgb = image_rgb[y0:y1, x0:x1]
    disc, cup = disc[y0:y1, x0:x1], cup[y0:y1, x0:x1]

    # Pipeline'daki circular_crop ile aynı dairesel maske
    h, w = image_rgb.shape[:2]
    circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle, (w // 2, h // 2), int(min(w // 2, h // 2) * 0.98), 255, -1)
    image_rgb = cv2.bitwise_and(image_rgb, image_rgb, mask=circle)

    image_rgb = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA)
    disc = cv2.resize(disc, (size, size), interpolation=cv2.INTER_NEAREST)
    cup = cv2.resize(cup, (size, size), interpolation=cv2.INTER_NEAREST)

    return (apply_clahe(image_rgb) if clahe else image_rgb), disc, cup


def _load_one(args: tuple[str, str, int, bool]):
    image_path, mask_path, size, clahe = args
    bgr = cv2.imread(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV BGR okur
    disc, cup = read_disc_cup_mask(mask_path)
    return preprocess_refuge_sample(rgb, disc, cup, size=size, clahe=clahe)


def build_refuge_cache(
    pairs: list[dict[str, Path]],
    cache_path: str | Path,
    size: int = 512,
    workers: int = 2,
    raw: bool = False,
) -> None:
    """Tüm çiftleri ön işleyip tek bir .npz dosyasına kaydeder.

    raw=True: görüntüler CLAHE uygulanmadan kaydedilir (v2 eğitimi için).
    """
    n = len(pairs)
    images = np.zeros((n, size, size, 3), dtype=np.uint8)
    masks = np.zeros((n, 2, size, size), dtype=np.uint8)  # kanal 0: disk, kanal 1: cup
    names = np.array([p["image"].stem for p in pairs])

    jobs = [(str(p["image"]), str(p["mask"]), size, not raw) for p in pairs]
    with Pool(workers) as pool:
        for i, (img, disc, cup) in enumerate(pool.imap(_load_one, jobs, chunksize=4)):
            images[i], masks[i, 0], masks[i, 1] = img, disc, cup
            if (i + 1) % 200 == 0 or i + 1 == n:
                print(f"  {i + 1}/{n} görüntü hazırlandı")

    np.savez(cache_path, images=images, masks=masks, names=names)


def load_refuge_cache(cache_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(cache_path)
    return data["images"], data["masks"], data["names"]


# ===== Augmentation =====

def augment(image: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Çevirme, hafif döndürme ve parlaklık değişimi (maskelere de aynı geometri)."""
    masks = masks.transpose(1, 2, 0)  # (2, H, W) -> (H, W, 2)

    if random.random() < 0.5:
        image, masks = image[:, ::-1], masks[:, ::-1]
    if random.random() < 0.5:
        image, masks = image[::-1], masks[::-1]

    angle = random.uniform(-20, 20)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (w, h), flags=cv2.INTER_LINEAR)
    masks = cv2.warpAffine(np.ascontiguousarray(masks), matrix, (w, h), flags=cv2.INTER_NEAREST)

    alpha = random.uniform(0.85, 1.15)
    beta = random.uniform(-15, 15)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    return image, masks.transpose(2, 0, 1)


def strong_augment(image: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v2: farklı kameralara dayanıklılık için güçlü geometri + renk augmentation'ı.

    Ham (CLAHE uygulanmamış) görüntü üzerinde çalışır:
    - ölçek ve kaydırma: farklı kameralarda optik diskin boyutu ve yeri değişir
    - kanal başına renk kazancı, gama, doygunluk: farklı kamera renk tonları
    - bulanıklık: odak / çözünürlük farkları
    """
    masks = masks.transpose(1, 2, 0)

    # Geometri: çevirme + döndürme + ölçek + kaydırma
    if random.random() < 0.5:
        image, masks = image[:, ::-1], masks[:, ::-1]
    if random.random() < 0.5:
        image, masks = image[::-1], masks[::-1]

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-25, 25), random.uniform(0.75, 1.25))
    matrix[:, 2] += np.random.uniform(-0.08, 0.08, size=2) * (w, h)
    image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (w, h), flags=cv2.INTER_LINEAR)
    masks = cv2.warpAffine(np.ascontiguousarray(masks), matrix, (w, h), flags=cv2.INTER_NEAREST)

    background = image.max(axis=2) == 0  # göz dışındaki siyah alan siyah kalsın

    # Renk: kanal başına kazanç ve gama
    img = image.astype(np.float32) / 255.0
    img *= np.random.uniform(0.7, 1.3, size=3).astype(np.float32)
    img = np.clip(img, 0, 1) ** random.uniform(0.7, 1.5)
    image = (img * 255).astype(np.uint8)

    # Doygunluk
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=random.uniform(0.6, 1.4))
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Ara sıra bulanıklık
    if random.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=random.uniform(0.5, 2.0))

    image[background] = 0
    return image, masks.transpose(2, 0, 1)


# ===== PyTorch Dataset =====

class DiscCupDataset(Dataset):
    """Her örnek: (3, 512, 512) görüntü ve (2, 512, 512) disk/cup maskesi."""

    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray,
        train: bool = True,
        raw: bool = False,
    ) -> None:
        """raw=True: görüntüler ham; güçlü augmentation sonrası CLAHE burada uygulanır (v2)."""
        self.images = images
        self.masks = masks
        self.train = train
        self.raw = raw

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image, masks = self.images[idx], self.masks[idx]
        if self.train:
            image, masks = strong_augment(image, masks) if self.raw else augment(image, masks)
        if self.raw:
            image = apply_clahe(np.ascontiguousarray(image))

        # Pipeline ile aynı: sadece 255'e bölme
        x = torch.from_numpy(np.ascontiguousarray(image).transpose(2, 0, 1).copy()).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(masks)).float()
        return x, y
