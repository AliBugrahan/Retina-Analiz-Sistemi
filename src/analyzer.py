"""Eğitilmiş üç modeli birleştiren retina analiz sistemi (demo için).

Her model, eğitimde gördüğü ön işlemenin AYNISIYLA çalıştırılır:
- Damar U-Net:     kırp -> 512 -> yeşil kanal + CLAHE        (datasets.py)
- Disk/cup U-Net:  kırp -> 512 -> LAB-CLAHE                  (refuge_data.py)
- Retinopati:      kırp -> 384 -> Ben Graham -> ImageNet norm (dr_data.py)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from src.dr_data import preprocess_for_dr, to_model_tensor
from src.dr_grading import DR_LABELS, apply_thresholds, build_dr_model
from src.explainability import GradCAM, overlay_heatmap
from src.preprocessing import apply_clahe, circular_crop, extract_green_channel
from src.refuge_training import postprocess
from src.segmentation import UNet, compute_cdr

# v2 dosyaları varsa onlar, yoksa ilk sürüm kullanılır.
VESSEL_FILE = "vessel_unet_drive.pth"
DISC_CUP_FILES = ["disc_cup_unet_refuge_v2.pth", "disc_cup_unet_refuge.pth"]
DR_VERSIONS = [
    {  # v2: 512 piksel, halka düzeltmeli
        "weights": "dr_efficientnet_b0_v2.pth",
        "thresholds": "dr_thresholds_v2.json",
        "config": "dr_config_v2.json",
    },
    {  # v1: 384 piksel
        "weights": "dr_efficientnet_b0.pth",
        "thresholds": "dr_thresholds.json",
        "config": None,
    },
]
DISC_THRESHOLDS = (0.5, 0.3, 0.15)  # model emin değilse eşiği adım adım düşür


@dataclass
class RetinaResult:
    image_512: np.ndarray        # kırpılmış, 512x512 renkli görüntü
    vessel_overlay: np.ndarray   # damarlar kırmızı olarak işaretli
    disc_cup_overlay: np.ndarray # disk (sarı) ve cup (camgöbeği) sınırları
    gradcam_overlay: np.ndarray  # retinopati modelinin baktığı bölgeler
    dr_score: float
    dr_grade: int
    dr_label: str
    cdr: dict
    disc_confidence: str         # "yüksek", "düşük" ya da "bulunamadı"
    vessel_ratio: float          # damar piksellerinin göz alanına oranı
    model_versions: dict         # hangi ağırlık dosyalarının kullanıldığı


# ===== Yardımcılar =====

def crop_and_fov(image_rgb: np.ndarray, size: int, shrink: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """circular_crop ile kırpıp boyutlandırır, göz bölgesi maskesini de döndürür.

    Kırpılan alan kare değilse daire boyutlandırmadan sonra elipse dönüşür;
    maskeyi aynı adımlardan geçirerek bunu doğru takip ediyoruz.
    """
    cropped = circular_crop(image_rgb)
    h, w = cropped.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(min(w // 2, h // 2) * 0.98 * shrink), 1, -1)

    image = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 görüntüyü (1, C, H, W) ve 0-1 aralığında tensöre çevirir."""
    if image.ndim == 2:
        image = image[:, :, None]
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0


def draw_contours(image: np.ndarray, disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
    out = image.copy()
    for mask, color in ((disc, (255, 220, 0)), (cup, (0, 230, 230))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


# ===== Analiz sistemi =====

class RetinaAnalyzer:
    def __init__(self, weights_dir: str | Path, device: str | None = None) -> None:
        weights_dir = Path(weights_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Hangi dosyaları kullanacağımızı seç
        disc_file = next((f for f in DISC_CUP_FILES if (weights_dir / f).exists()), None)
        dr_version = next(
            (v for v in DR_VERSIONS
             if all((weights_dir / v[k]).exists() for k in ("weights", "thresholds", "config") if v[k])),
            None,
        )
        missing = []
        if not (weights_dir / VESSEL_FILE).exists():
            missing.append(VESSEL_FILE + " (02 notebook)")
        if disc_file is None:
            missing.append("disc_cup_unet_refuge*.pth (04 notebook)")
        if dr_version is None:
            missing.append("dr_efficientnet_b0*.pth + dr_thresholds*.json (03 notebook)")
        if missing:
            raise FileNotFoundError(f"{weights_dir} içinde eksik dosyalar: {missing}")

        def load(model: torch.nn.Module, filename: str) -> torch.nn.Module:
            state = torch.load(weights_dir / filename, map_location=self.device)
            model.load_state_dict(state)
            return model.to(self.device).eval()

        self.vessel_model = load(UNet(in_channels=1, out_channels=1), VESSEL_FILE)
        self.disc_cup_model = load(UNet(in_channels=3, out_channels=2), disc_file)
        self.dr_model = load(
            build_dr_model("efficientnet_b0", pretrained=False, regression=True), dr_version["weights"]
        )

        with open(weights_dir / dr_version["thresholds"]) as f:
            self.dr_thresholds = tuple(json.load(f))

        self.dr_config = {"size": 384, "remask": False}
        if dr_version["config"]:
            with open(weights_dir / dr_version["config"]) as f:
                self.dr_config.update(json.load(f))

        self.model_versions = {
            "vessel": VESSEL_FILE,
            "disc_cup": disc_file,
            "dr": dr_version["weights"],
        }

    # ----- Modül 1: damarlar -----
    @torch.no_grad()
    def _vessels(self, image_512: np.ndarray, fov: np.ndarray) -> np.ndarray:
        model_input = apply_clahe(extract_green_channel(image_512))
        prob = torch.sigmoid(self.vessel_model(to_tensor(model_input).to(self.device)))
        return ((prob[0, 0].cpu().numpy() > 0.5) & (fov > 0)).astype(np.uint8)

    # ----- Modül 2: optik disk ve cup -----
    @torch.no_grad()
    def _disc_cup(self, image_512: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        """Disk ve cup maskeleri + güven düzeyi.

        Model %50 eşiğinde disk bulamazsa (ör. farklı kameradan gelen soluk bir disk)
        eşiği düşürerek tekrar dener ve sonucu "düşük güven" olarak işaretler.
        """
        model_input = apply_clahe(image_512)
        probs = torch.sigmoid(self.disc_cup_model(to_tensor(model_input).to(self.device)))
        probs = probs[0].cpu().numpy()

        for threshold in DISC_THRESHOLDS:
            disc, cup = postprocess(probs, threshold=threshold)
            if disc.sum() > 0 and cup.sum() > 0:
                confidence = "yüksek" if threshold == DISC_THRESHOLDS[0] else "düşük"
                return disc, cup, confidence
        return disc, cup, "bulunamadı"

    # ----- Modül 3: retinopati derecesi + Grad-CAM -----
    def _dr_with_gradcam(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        size = self.dr_config["size"]
        dr_input = preprocess_for_dr(image_rgb, size=size, remask=self.dr_config["remask"])
        x = to_model_tensor(dr_input).unsqueeze(0).to(self.device)

        cam = GradCAM(self.dr_model)
        try:
            heatmap, score = cam.generate(x)
        finally:
            cam.close()

        # Göz dışındaki ısı lekelerini temizle. v2 modeli dairenin dış %10'unu
        # gri görüyor (halka düzeltmesi); ısı haritasını da o sınırda kesiyoruz.
        shrink = 0.9 if self.dr_config["remask"] else 1.0
        display, fov = crop_and_fov(image_rgb, size, shrink=shrink)
        heatmap = heatmap * fov

        return float(np.clip(score, 0.0, 4.0)), overlay_heatmap(display, heatmap)

    # ----- Hepsi birden -----
    def analyze(self, image_rgb: np.ndarray) -> RetinaResult:
        image_512, fov = crop_and_fov(image_rgb, 512)

        vessels = self._vessels(image_512, fov)
        vessel_overlay = image_512.copy()
        vessel_overlay[vessels > 0] = (255, 40, 40)

        disc, cup, disc_confidence = self._disc_cup(image_512)
        cdr = compute_cdr(disc, cup)

        dr_score, gradcam_overlay = self._dr_with_gradcam(image_rgb)
        dr_grade = int(apply_thresholds(np.array([dr_score]), self.dr_thresholds)[0])

        return RetinaResult(
            image_512=image_512,
            vessel_overlay=vessel_overlay,
            disc_cup_overlay=draw_contours(image_512, disc, cup),
            gradcam_overlay=gradcam_overlay,
            dr_score=round(dr_score, 2),
            dr_grade=dr_grade,
            dr_label=DR_LABELS[dr_grade],
            cdr=cdr,
            disc_confidence=disc_confidence,
            vessel_ratio=float(vessels.sum() / fov.sum()),
            model_versions=self.model_versions,
        )
