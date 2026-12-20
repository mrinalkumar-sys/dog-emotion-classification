# Dog Emotion Classification (PyTorch)

End-to-end computer vision and data analytics pipeline classifying dog expressions into **4 emotion classes** (`angry`, `happy`, `relaxed`, `sad`), built and trained on a single **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** with mixed precision (`AMP`).

## Key Results (Held-Out Test Set — `590` Images)

- **Dataset Curation:** `4,000` raw images → removed `4` exact duplicates (`MD5`) and `66` near-duplicates (`pHash ≤ 4`) → **`3,930` curated images** (`angry: 952`, `happy: 1,000`, `relaxed: 1,000`, `sad: 978`), stratified `70 / 15 / 15` (`train=2,751`, `val=589`, `test=590`).

| Model | Params | Val Acc | Test Acc | Test Macro F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fused_efficientnet_resnet`** (Feature Fusion) | `29.2M` | **`86.42%`** | **`84.75%`** | **`0.8480`** | `0.8487` | `0.8475` |
| **`soft_vote`** (`0.35` ResNet50 + `0.65` EfficientNetB0) | — | `~84.2%` | `83.90%` | `0.8401` | `0.8436` | `0.8389` |
| `efficientnet_b0` | `4.0M` | `82.51%` | `81.86%` | `0.8190` | `0.8207` | `0.8184` |
| `resnet50` | `23.5M` | `80.14%` | `79.66%` | `0.7990` | `0.8053` | `0.7965` |
| `vgg16` | `14.8M` | `78.61%` | `77.80%` | `0.7785` | `0.7811` | `0.7780` |
| `mobilenet_v2` | `2.2M` | `75.89%` | `76.61%` | `0.7647` | `0.7697` | `0.7657` |
| `densenet121` | `7.0M` | `77.08%` | `76.44%` | `0.7661` | `0.7720` | `0.7642` |
| `baseline_cnn` (from scratch, tuned) | `1.2M` | `53.82%` | `52.03%` | `0.5197` | `0.5308` | `0.5197` |

### Per-Class F1 — Best Model (`fused_efficientnet_resnet`)
- `angry`: **`0.875`** (`89.1%` precision, `86.0%` recall)
- `happy`: **`0.874`** (`86.8%` precision, `88.0%` recall)
- `sad`: **`0.833`** (`83.6%` precision, `83.0%` recall)
- `relaxed`: **`0.809`** (`79.9%` precision, `82.0%` recall)

### Analytics & Error Analysis Insights
- **Baseline tuning (`47.97% → 52.03%`):** Learning curves revealed heavy underfitting at epoch 40 from aggressive `Dropout2d` on early conv blocks. Removing early spatial dropout, switching to `CosineAnnealingLR`, and training 60 epochs improved Macro F1 from `0.4626` to `0.5197` with zero overfitting.
- **Transfer learning jump (`+29.83%`):** `EfficientNetB0` (`4.0M` params) beat `ResNet50` (`23.5M` params) by `+2.20%` with stronger generalization.
- **Ensembling works:** Validation-tuned soft voting (`w_res=0.35`, `w_eff=0.65`) fixed **47 test errors** vs. `ResNet50` while introducing only **22** (`+25` net). Feature-level fusion pushed performance further to **`84.75%` accuracy / `0.8480` Macro F1**, beating every single model on **all 4 emotion classes**.
- **Dominant error mode (`relaxed ↔ sad`):** Across all models, resting/closed-eye dogs drive the highest confusion (`12%–14%` even on the fused model).
- **Label noise & framing outliers:** Inspecting top-confidence errors (`reports/error_gallery.png`) surfaced likely mislabeled samples (calm/panting dogs labeled `angry`) and wide outdoor frames where the dog occupies a small corner.
- **Grad-CAM verification (`reports/gradcam/`):** Confirms predictions focus on facial cues (snout, mouth/tongue, eyes) rather than background clutter.

## Resume-Ready Bullet Points (Verified from This Run)
- Curated **3,930** dog emotion images across 4 classes (deduplicating 4 exact MD5 and 66 perceptual-hash near-duplicates), performed EDA, and built a tuned regularized PyTorch CNN baseline (**52.03% accuracy, 0.52 F1**).
- Benchmarked **5 pretrained CNN backbones** (`ResNet50`, `EfficientNetB0`, `VGG16`, `MobileNetV2`, `DenseNet121`) via 2-phase transfer learning with AMP on a 4 GB GPU, with **`EfficientNetB0`** leading at **81.86% accuracy (0.82 F1)** and **`ResNet50`** at **79.66% accuracy (0.80 F1)**.
- Engineered a **fused EfficientNetB0 + ResNet50** feature-concatenation model achieving **84.75% accuracy and 0.848 macro F1** (vs. **83.90%** validation-tuned soft voting), validated with confusion matrices, misclassification auditing, and **Grad-CAM** explainability plus an interactive **Streamlit** demo.

## Visual Highlights

| Benchmark Comparison | Soft-Voting Weight Tuning |
| :---: | :---: |
| ![Benchmark Comparison](reports/benchmark_comparison.png) | ![Soft-Voting Weight Tuning](reports/ensemble_weight_tuning.png) |

| Normalized Confusion Matrices | Per-Class F1 Comparison |
| :---: | :---: |
| ![Confusion Matrices](reports/confusion_matrices.png) | ![Per-Class F1](reports/per_class_f1.png) |

| Grad-CAM Explainability | Top Misclassifications |
| :---: | :---: |
| ![Grad-CAM Grid](reports/gradcam/fused_efficientnet_resnet_gradcam_grid.jpg) | ![Error Gallery](reports/error_gallery.jpg) |

## Reproducing the Pipeline

```powershell
# Activate .venv with all caches/temp dirs pinned to Drive D
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\activate_d_env.ps1

python -m src.curate_data
python -m src.eda
python -m src.train_baseline
python -m src.benchmark --skip-existing
python -m src.ensemble
python -m src.evaluate
streamlit run app.py
```

## Project Layout

```text
data/
  raw/        # Extracted 4-class dataset
  cleaned/    # Verified, deduplicated RGB JPEGs (3,930)
  split/      # Stratified 70/15/15 train / val / test splits
models/       # Saved PyTorch checkpoints (.pt)
reports/      # Curation funnel, EDA, learning curves, CSV leaderboard, confusion matrices, Grad-CAM
src/          # Modular curation, EDA, models, training, ensemble, evaluation code
app.py        # Streamlit interactive demo app
```
