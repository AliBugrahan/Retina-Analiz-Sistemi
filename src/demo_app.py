"""Gradio arayüzü: fundus fotoğrafı yükle, üç modelin sonucunu gör."""

from __future__ import annotations

import gradio as gr
import numpy as np

from src.analyzer import RetinaAnalyzer

DISCLAIMER = (
    "*Bu sistem bir ders projesidir ve karar destek amaçlıdır; tıbbi teşhis koymaz. "
    "Sonuçlar bir göz doktoru tarafından değerlendirilmelidir.*"
)


def format_summary(result) -> str:
    """Sonuçları okunabilir bir Markdown metnine çevirir."""
    cdr = result.cdr
    if result.disc_confidence == "bulunamadı":
        glaucoma_text = "- Optik disk ya da cup bulunamadı, CDR hesaplanamadı.\n\n"
    else:
        glaucoma_text = (
            f"- **Dikey CDR:** {cdr['vertical_cdr']}\n"
            f"- **Yorum:** {cdr['risk_level']}\n"
        )
        if result.disc_confidence == "düşük":
            glaucoma_text += (
                "- ⚠️ **Düşük güven:** Model optik diski net seçemedi "
                "(muhtemelen farklı bir kamera/görüntü tipi). Sonuca temkinli yaklaşın.\n"
            )
        glaucoma_text += "\n"

    return (
        "### Diyabetik retinopati\n"
        f"- **Tahmini evre:** {result.dr_label}\n"
        f"- **Model skoru:** {result.dr_score} / 4.0\n\n"
        "### Glokom göstergesi (cup / disk oranı)\n"
        f"{glaucoma_text}"
        "### Damarlar\n"
        f"- **Damar yoğunluğu:** göz alanının %{100 * result.vessel_ratio:.1f}'i\n\n"
        f"{DISCLAIMER}"
    )


def build_demo(analyzer: RetinaAnalyzer, examples: list[str] | None = None) -> gr.Blocks:
    def run(image: np.ndarray | None):
        if image is None:
            return None, None, None, None, "Lütfen bir fundus fotoğrafı yükleyin."
        result = analyzer.analyze(image)
        return (
            result.image_512,
            result.vessel_overlay,
            result.disc_cup_overlay,
            result.gradcam_overlay,
            format_summary(result),
        )

    with gr.Blocks(title="Retina Analiz Sistemi") as demo:
        gr.Markdown(
            "# Retina Analiz Sistemi\n"
            "Klasik görüntü işleme + U-Net segmentasyon + EfficientNet derecelendirme + Grad-CAM"
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="numpy", label="Fundus fotoğrafı")
                button = gr.Button("Analiz et", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=image_in, label="Örnek görüntüler")
            with gr.Column(scale=1):
                summary = gr.Markdown()

        with gr.Row():
            out_pre = gr.Image(label="1. Kırpılmış görüntü")
            out_vessel = gr.Image(label="2. Damar segmentasyonu (U-Net)")
            out_disc = gr.Image(label="3. Optik disk (sarı) ve cup (camgöbeği)")
            out_cam = gr.Image(label="4. Retinopati modeli nereye bakıyor? (Grad-CAM)")

        button.click(run, inputs=image_in, outputs=[out_pre, out_vessel, out_disc, out_cam, summary])

    return demo
