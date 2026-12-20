"""End-to-end smoke test on temporary synthetic images.

Verifies curation (corrupt/tiny/exact-dup filtering + stratified split), EDA,
BaselineCNN training, pretrained backbone benchmark (no download), fused
EfficientNetB0+ResNet50 ensemble, soft voting, evaluation, and Grad-CAM without
polluting the real data/, models/, or reports/ folders.

Usage:
    python -m src.smoke_test
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src import config
from src.benchmark import run_benchmark
from src.curate_data import curate_and_split
from src.eda import run_eda
from src.ensemble import run_ensemble
from src.evaluate import run_evaluation
from src.train_baseline import train_baseline


def _generate_synthetic_raw(raw_dir: Path, images_per_class: int = 8) -> None:
    rng = np.random.default_rng(42)
    base_colors = {
        "angry": (210, 60, 60),
        "happy": (60, 200, 90),
        "relaxed": (70, 130, 220),
        "sad": (130, 100, 180),
    }
    for cls, rgb in base_colors.items():
        cls_dir = raw_dir / "Dog Emotion" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(images_per_class):
            arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            # Blend class tint so synthetic patterns differ slightly per class
            tint = np.array(rgb, dtype=np.uint8).reshape(1, 1, 3)
            arr = (0.45 * arr + 0.55 * tint).astype(np.uint8)
            img = Image.fromarray(arr)
            img.save(cls_dir / f"{cls}_{i}.jpg", quality=92)

    # Inject 1 corrupt file, 1 tiny image, and 1 exact duplicate to verify filters
    corrupt_path = raw_dir / "Dog Emotion" / "angry" / "bad_corrupt.jpg"
    corrupt_path.write_bytes(b"not a real jpeg")

    tiny = Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8))
    tiny.save(raw_dir / "Dog Emotion" / "happy" / "bad_tiny.jpg")

    src_dup = raw_dir / "Dog Emotion" / "sad" / "sad_0.jpg"
    dst_dup = raw_dir / "Dog Emotion" / "relaxed" / "cross_dup.jpg"
    shutil.copy2(src_dup, dst_dup)


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="dog_emotion_smoke_"))
    print(f"Running smoke test in temporary directory: {tmp_root}")
    try:
        raw_dir = tmp_root / "raw"
        cleaned_dir = tmp_root / "cleaned"
        split_dir = tmp_root / "split"
        models_dir = tmp_root / "models"
        reports_dir = tmp_root / "reports"

        _generate_synthetic_raw(raw_dir, images_per_class=8)

        # 1. Curation & split
        curation = curate_and_split(
            raw_dir=raw_dir,
            cleaned_dir=cleaned_dir,
            split_dir=split_dir,
            reports_dir=reports_dir,
            phash_threshold=-1,  # keep all unique synthetic images for split count check
        )
        assert curation["corrupt_removed"] == 1, f"Expected 1 corrupt, got {curation['corrupt_removed']}"
        assert curation["tiny_removed"] == 1, f"Expected 1 tiny, got {curation['tiny_removed']}"
        assert curation["exact_duplicates_removed"] == 1, f"Expected 1 dup, got {curation['exact_duplicates_removed']}"
        assert curation["cross_class_exact_duplicates"] == 1

        # 2. EDA
        eda = run_eda(split_dir=split_dir, reports_dir=reports_dir)
        assert eda["total_images"] == 32
        assert (reports_dir / "eda_class_balance.png").exists()
        assert (reports_dir / "eda_sample_grid.png").exists()

        # 3. Baseline CNN (1 epoch)
        base = train_baseline(
            split_dir=split_dir,
            models_dir=models_dir,
            reports_dir=reports_dir,
            epochs=1,
            batch_size=4,
            num_workers=0,
        )
        assert Path(base["checkpoint"]).exists()

        # 4. Benchmark subset (resnet50 & efficientnet_b0, no internet download)
        df = run_benchmark(
            backbones=["resnet50", "efficientnet_b0"],
            split_dir=split_dir,
            models_dir=models_dir,
            reports_dir=reports_dir,
            batch_size=4,
            head_epochs=1,
            finetune_epochs=1,
            num_workers=0,
            pretrained=False,
        )
        assert len(df) == 3  # baseline + 2 backbones
        assert (reports_dir / "benchmark_results.csv").exists()

        # 5. Fused EfficientNetB0 + ResNet50 + Soft voting
        ens = run_ensemble(
            split_dir=split_dir,
            models_dir=models_dir,
            reports_dir=reports_dir,
            batch_size=4,
            head_epochs=1,
            finetune_epochs=1,
            num_workers=0,
            init_from_benchmark=True,
            pretrained=False,
        )
        assert Path(ens["feature_fusion"]["checkpoint"]).exists()
        assert ens["soft_voting"] is not None

        # 6. Evaluation & Grad-CAM
        ev = run_evaluation(
            split_dir=split_dir,
            models_dir=models_dir,
            reports_dir=reports_dir,
            gradcam_model="fused_efficientnet_resnet",
            batch_size=4,
            num_workers=0,
        )
        assert "fused_efficientnet_resnet" in ev["evaluated_models"]
        assert (reports_dir / "confusion_matrices.png").exists()
        assert (reports_dir / "gradcam" / "fused_efficientnet_resnet_gradcam_grid.png").exists()

        print("\nSMOKE TEST PASSED: all stages executed and generated artifacts cleanly.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
