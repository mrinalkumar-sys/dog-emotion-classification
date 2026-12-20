"""Dataset curation and stratified splitting pipeline.

Steps performed:
1. Discover class folders (case-insensitive match for angry/happy/relaxed/sad).
2. Remove corrupted or unreadable images.
3. Filter out images smaller than MIN_IMAGE_SIZE.
4. Remove exact duplicates using MD5 checksums.
5. Remove near-duplicates using perceptual hashes (pHash).
6. Convert valid images to RGB JPEGs inside data/cleaned/<class>/.
7. Create a stratified train/val/test split inside data/split/.
8. Export curation summary JSON and funnel visualization.

Usage:
    python -m src.curate_data
    python -m src.curate_data --raw-dir data/raw --phash-threshold 4
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src import config
from src.utils import save_json, seed_everything

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_images(raw_dir: Path, classes: List[str]) -> List[Tuple[Path, str]]:
    """Recursively locate image files whose parent folder matches a class name."""
    class_lookup = {c.lower(): c for c in classes}
    found: List[Tuple[Path, str]] = []

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}\n"
            f"Download the Dog Emotion dataset and place the class folders "
            f"({', '.join(classes)}) inside {raw_dir}."
        )

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        parent_name = path.parent.name.lower()
        if parent_name in class_lookup:
            found.append((path, class_lookup[parent_name]))

    return found


def file_md5(path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def plot_curation_funnel(summary: dict, out_path: Path) -> None:
    """Save horizontal bar chart of dataset curation funnel."""
    stages = [
        ("Raw discovered", summary["raw_total"]),
        ("After corrupt filter", summary["after_corrupt_filter"]),
        ("After min-size filter", summary["after_size_filter"]),
        ("After exact dedup", summary["after_exact_dedup"]),
        ("Final (after pHash dedup)", summary["final_total"]),
    ]
    labels = [s[0] for s in stages][::-1]
    values = [s[1] for s in stages][::-1]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#2b8a3e", "#3b82f6", "#60a5fa", "#93c5fd", "#cbd5e1"]
    bars = ax.barh(labels, values, color=colors, edgecolor="#1e293b", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(
            val + max(values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("Number of Images")
    ax.set_title("Dataset Curation Funnel")
    ax.set_xlim(0, max(values) * 1.15 if values else 10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def curate_and_split(
    raw_dir: Path,
    cleaned_dir: Path,
    split_dir: Path,
    min_size: int = config.MIN_IMAGE_SIZE,
    phash_threshold: int = config.PHASH_THRESHOLD,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict:
    """Run full curation, deduplication, and stratified splitting pipeline."""
    seed_everything(seed)

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    discovered = discover_images(raw_dir, config.CLASSES)
    if not discovered:
        raise RuntimeError(
            f"No images found under {raw_dir} in folders {config.CLASSES}."
        )

    # Prepare clean output dirs
    for d in (cleaned_dir, split_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    for cls in config.CLASSES:
        (cleaned_dir / cls).mkdir(parents=True, exist_ok=True)

    raw_counts = Counter(cls for _, cls in discovered)
    corrupt_removed = 0
    tiny_removed = 0
    exact_dup_removed = 0
    cross_class_exact_dups = 0
    near_dup_removed = 0
    cross_class_near_dups = 0

    seen_md5: Dict[str, str] = {}
    kept_phashes: List[np.ndarray] = []
    kept_phash_classes: List[str] = []
    kept_records: List[Tuple[Path, str]] = []

    print(f"Found {len(discovered)} raw images across {dict(raw_counts)}")

    for idx, (src_path, cls) in enumerate(tqdm(discovered, desc="Curating images")):
        # 1. Verify image integrity & decode
        try:
            with Image.open(src_path) as img:
                img.verify()
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                width, height = img.size
        except Exception:
            corrupt_removed += 1
            continue

        # 2. Filter tiny images
        if width < min_size or height < min_size:
            tiny_removed += 1
            continue

        # 3. Exact duplicate check (MD5)
        digest = file_md5(src_path)
        if digest in seen_md5:
            exact_dup_removed += 1
            if seen_md5[digest] != cls:
                cross_class_exact_dups += 1
            continue
        seen_md5[digest] = cls

        # 4. Near-duplicate check (perceptual hash Hamming distance)
        phash_bits = np.asarray(imagehash.phash(img).hash, dtype=np.uint8).reshape(-1)
        if phash_threshold >= 0 and kept_phashes:
            matrix = np.asarray(kept_phashes, dtype=np.uint8)
            dists = np.sum(matrix != phash_bits, axis=1)
            min_idx = int(np.argmin(dists))
            if int(dists[min_idx]) <= phash_threshold:
                near_dup_removed += 1
                if kept_phash_classes[min_idx] != cls:
                    cross_class_near_dups += 1
                continue

        kept_phashes.append(phash_bits)
        kept_phash_classes.append(cls)

        # Save normalized RGB JPEG
        dst_path = cleaned_dir / cls / f"{cls}_{idx:05d}.jpg"
        img.save(dst_path, format="JPEG", quality=95)
        kept_records.append((dst_path, cls))

    if len(kept_records) < len(config.CLASSES) * 3:
        raise RuntimeError(
            f"Too few valid images left after curation ({len(kept_records)}). "
            "Check your dataset path and curation thresholds."
        )

    # 5. Stratified train / val / test split
    paths = [r[0] for r in kept_records]
    labels = [r[1] for r in kept_records]

    X_train, X_temp, y_train, y_temp = train_test_split(
        paths,
        labels,
        train_size=train_ratio,
        stratify=labels,
        random_state=seed,
    )
    relative_val = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=relative_val,
        stratify=y_temp,
        random_state=seed,
    )

    split_counts: Dict[str, Dict[str, int]] = {}
    for split_name, xs, ys in (
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ):
        for cls in config.CLASSES:
            (split_dir / split_name / cls).mkdir(parents=True, exist_ok=True)
        for src, cls in zip(xs, ys):
            shutil.copy2(src, split_dir / split_name / cls / src.name)
        split_counts[split_name] = dict(sorted(Counter(ys).items()))

    after_corrupt = len(discovered) - corrupt_removed
    after_size = after_corrupt - tiny_removed
    after_exact = after_size - exact_dup_removed

    summary = {
        "raw_dir": str(raw_dir),
        "raw_total": len(discovered),
        "raw_class_counts": dict(sorted(raw_counts.items())),
        "corrupt_removed": corrupt_removed,
        "after_corrupt_filter": after_corrupt,
        "tiny_removed": tiny_removed,
        "min_image_size": min_size,
        "after_size_filter": after_size,
        "exact_duplicates_removed": exact_dup_removed,
        "cross_class_exact_duplicates": cross_class_exact_dups,
        "after_exact_dedup": after_exact,
        "near_duplicates_removed": near_dup_removed,
        "cross_class_near_duplicates": cross_class_near_dups,
        "phash_threshold": phash_threshold,
        "final_total": len(kept_records),
        "final_class_counts": dict(sorted(Counter(labels).items())),
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "split_counts": split_counts,
        "seed": seed,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, reports_dir / "curation_summary.json")
    plot_curation_funnel(summary, reports_dir / "curation_funnel.png")

    print("\n--- Curation Summary ---")
    print(f"Raw images:             {summary['raw_total']}")
    print(f"Removed corrupt:        {corrupt_removed}")
    print(f"Removed tiny (<{min_size}px):   {tiny_removed}")
    print(f"Removed exact dups:     {exact_dup_removed} (cross-class: {cross_class_exact_dups})")
    print(f"Removed near dups:      {near_dup_removed} (cross-class: {cross_class_near_dups})")
    print(f"Final curated images:   {summary['final_total']}")
    print(f"Splits: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"Saved summary to {reports_dir / 'curation_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and split Dog Emotion dataset.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument("--cleaned-dir", type=Path, default=config.CLEANED_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--min-size", type=int, default=config.MIN_IMAGE_SIZE)
    parser.add_argument("--phash-threshold", type=int, default=config.PHASH_THRESHOLD)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    curate_and_split(
        raw_dir=args.raw_dir,
        cleaned_dir=args.cleaned_dir,
        split_dir=args.split_dir,
        min_size=args.min_size,
        phash_threshold=args.phash_threshold,
        seed=args.seed,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
