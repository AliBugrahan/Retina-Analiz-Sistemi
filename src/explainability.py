"""Modül 4: Grad-CAM ile Model Açıklanabilirliği.

Modelin diyabetik retinopati veya hastalık tahmini yaparken görüntünün hangi
bölgelerine (mikroanevrizma, eksüda, kanama vb.) odaklandığını ısı haritası
olarak görselleştirir.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


def find_last_conv_layer(model: nn.Module) -> nn.Module:
    """Modeldeki son Conv2d katmanını otomatik bulur."""
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Modelde Conv2d katmanı bulunamadı.")
    return last_conv


class GradCAM:
    """PyTorch modelleri için hafif ve genel amaçlı Grad-CAM."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or find_last_conv_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(
        self, _module: nn.Module, _inp: tuple, out: torch.Tensor
    ) -> None:
        self.activations = out.detach()

    def _save_gradient(
        self, _module: nn.Module, _grad_in: tuple, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_index: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Grad-CAM ısı haritası (0..1) ve model çıktısını döndürür."""
        self.model.zero_grad()
        output = self.model(input_tensor)

        if output.shape[1] == 1:
            score = output[0, 0]
        else:
            idx = int(output.argmax(dim=1).item()) if target_index is None else target_index
            score = output[0, idx]

        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hook'ları aktivasyon veya gradyan yakalayamadı.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam_resized = cv2.resize(cam, (w, h))
        return cam_resized, float(score.item())

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Isı haritasını orijinal/ön-işlenmiş RGB fundus görüntüsünün üzerine bindirir."""
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return blended
