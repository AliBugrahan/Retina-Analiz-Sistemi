# Retina Analiz Sistemi

Tek bir fundus (göz dibi) fotoğrafından üç analiz yapan derin öğrenme sistemi:

1. **Damar segmentasyonu** — U-Net (DRIVE)
2. **Diyabetik retinopati evresi (0–4)** — EfficientNet-B0, regresyon + QWK eşikleri (APTOS 2019)
3. **Optik disk / cup segmentasyonu ve glokom göstergesi (dikey CDR)** — U-Net (REFUGE2)

Retinopati modelinin kararı Grad-CAM ile görselleştirilir; üç model bir Gradio arayüzünde birleşir.

> Bu bir ders / öğrenme projesidir ve karar destek amaçlıdır; tıbbi teşhis koymaz.

## Sonuçlar

| Görev | Ölçüm | Doğrulama | Test |
| --- | --- | --- | --- |
| Damar segmentasyonu | Dice | 0.801 | – |
| Retinopati | QWK (ayarlı eşik) | 0.873 | 0.837 |
| Retinopati | Duyarlılık (hasta mı?) | %96.4 | %95.3 |
| Disk / cup | Disk Dice / Cup Dice | 0.942 / 0.846 | 0.942 / 0.836 |
| Glokom | AUC (tahmini CDR ile) | 0.929 | 0.928 |

- Retinopati ve disk/cup için veri %70 eğitim / %15 doğrulama / %15 test olarak bölündü; en iyi epoch ve eşikler doğrulamada seçildi, test setine bir kez bakıldı.
- Damar modelinde (20 etiketli görüntü) ayrı test seti yoktur; sonuç 4 doğrulama görüntüsüne dayanır.
- Klasik Frangi filtresi aynı görüntülerde Dice 0.617 verdi (U-Net: 0.801).

## Rapor ve sunum

- [Retina_Analiz_Sistemi_Rapor.pdf](Retina_Analiz_Sistemi_Rapor.pdf) — teknik rapor
- [Retina_Analiz_Sistemi_Sunum.pdf](Retina_Analiz_Sistemi_Sunum.pdf) — sunum

## Ekip

| Ad Soyad | Öğrenci no | Görev |
| --- | --- | --- |
| Ali Buğrahan İpek | 24120205025 | Kodlama: veri hazırlama, model eğitimleri, değerlendirme, demo |
| Deniz Demirtaş | 24120205060 | Problem tanımı ve veri setleri araştırması |
| Mustafa Berkay Çulha | 24120205058 | Sonuçların analizi, hata analizi ve sınırlılıklar |

## Klasör yapısı

```
src/          Python modülleri (ön işleme, modeller, eğitim, değerlendirme, demo)
notebooks/    Google Colab notebook'ları
```

| Notebook | Ne yapar |
| --- | --- |
| `Retina_Analiz_Sistemi.ipynb` | **Her şey tek dosyada** — kodlar, üç eğitim, test ölçümleri ve demo. Tek başına çalışır. |
| `02_train_drive_colab` | Damar U-Net eğitimi |
| `03_train_aptos_colab` / `_v2` / `_testsplit` | Retinopati: v1 (384 px), v2 (512 px, halka düzeltmesi), test setli sürüm |
| `04_train_refuge_colab` / `_v2` / `_testsplit` | Disk/cup: v1, v2 (renk augmentation), test setli sürüm |
| `05_demo_colab` | Gradio arayüzü |
| `06_frangi_vs_unet_colab` | Klasik yöntem karşılaştırması |

## Nasıl çalıştırılır

En kolayı `notebooks/Retina_Analiz_Sistemi.ipynb` dosyasını Google Colab'da açmak:

1. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU**
2. Colab'ın 🔑 (gizli anahtarlar) menüsüne `KAGGLE_USERNAME` ve `KAGGLE_KEY` ekle (`kaggle.json` dosyasındaki değerler).
3. Kaggle'da [APTOS 2019 yarışma kurallarını](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules) kabul et.
4. **Çalışma zamanı → Tümünü çalıştır**

Veriler ve eğitilen modeller Google Drive'a kaydedilir; GPU süresi biterse notebook kaldığı yerden devam eder. İlk çalıştırma toplam yaklaşık 2.5 saat sürer.

Ayrı notebook'lar `src/` klasörünü kullanır; repo Drive'da `MyDrive/retina_analysis/` olarak durmalıdır.

## Veri setleri

- [DRIVE](https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction) — Staal ve ark., 2004
- [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- [REFUGE2](https://www.kaggle.com/datasets/victorlemosml/refuge2) — Orlando ve ark., 2020

Veri setleri ve eğitilmiş model ağırlıkları boyutları nedeniyle bu depoda yoktur; notebook'lar veriyi Kaggle'dan kendisi indirir.

## Kaynaklar

- Ronneberger, Fischer, Brox (2015). U-Net. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Tan, Le (2019). EfficientNet. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
- Selvaraju ve ark. (2017). Grad-CAM. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Frangi ve ark. (1998). Multiscale vessel enhancement filtering.
