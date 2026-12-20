"""Exploratory Data Analysis (EDA) for the curated Dog Emotion dataset.

Generates:
- reports/eda_metadata.csv         (per-image width, height, aspect ratio, brightness, split)
- reports/eda_summary.json         (aggregate statistics per class and split)
- reports/eda_class_balance.png    (class counts across train/val/test)
- reports/eda_image_stats.png      (resolution, aspect ratio, brightness distributions)
- reports/eda_sample_grid.png      (sample images for each emotion class)

Usage:
    python -m src.eda
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src import config
from src.utils import save_json, seed_everything


def collect_metadata(split_dir: Path) -> pd.DataFrame:
    """Scan train/val/test folders and compute image-level analytics."""
    rows: List[dict] = []
    for split in ("train", "val", "test"):
        split_path = split_dir / split
        if not split_path.exists():
            continue
        for cls in config.CLASSES:
            cls_path = split_path / cls
            if not cls_path.exists():
                continue
            for img_path in sorted(cls_path.glob("*")):
                if not img_path.is_file():
                    continue
                with Image.open(img_path) as img:
                    rgb = img.convert("RGB")
                    w, h = rgb.size
                    arr = np.asarray(rgb, dtype=np.float32)
                    rows.append(
                        {
                            "path": str(img_path),
                            "split": split,
                            "class": cls,
                            "width": w,
                            "height": h,
                            "aspect_ratio": w / max(h, 1),
                            "file_size_kb": img_path.stat().st_size / 1024.0,
                            "mean_r": float(arr[:, :, 0].mean()),
                            "mean_g": float(arr[:, :, 1].mean()),
                            "mean_b": float(arr[:, :, 2].mean()),
                            "brightness": float(arr.mean()),
                            "contrast": float(arr.std()),
                        }
                    )
    return pd.DataFrame(rows)


def plot_class_balance(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of class counts across splits."""
    counts = df.groupby(["class", "split"]).size().unstack(fill_value=0)
    cols = [c for c in ("train", "val", "test") if c in counts.columns]
    counts = counts.reindex(config.CLASSES)[cols]

    ax = counts.plot(
        kind="bar",
        stacked=True,
        figsize=(8, 4.8),
        color=["#2563eb", "#f59e0b", "#10b981"][: len(cols)],
        edgecolor="#1e293b",
        linewidth=0.5,
    )
    ax.set_title("Curated Class Distribution Across Splits")
    ax.set_xlabel("Emotion Class")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=0)

    totals = counts.sum(axis=1)
    for idx, total in enumerate(totals):
        ax.text(idx, total + max(totals) * 0.02, f"{int(total)}", ha="center", fontweight="bold")

    ax.set_ylim(0, max(totals) * 1.15 if len(totals) else 10)
    ax.legend(title="Split")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_image_stats(df: pd.DataFrame, out_path: Path) -> None:
    """Plot width vs height scatter, aspect ratio histogram, and brightness by class."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    sns.scatterplot(
        data=df,
        x="width",
        y="height",
        hue="class",
        alpha=0.55,
        s=18,
        ax=axes[0],
    )
    axes[0].set_title("Image Resolution (W vs H)")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")

    sns.histplot(df["aspect_ratio"], bins=30, kde=True, color="#2563eb", ax=axes[1])
    axes[1].axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Square (1:1)")
    axes[1].set_title("Aspect Ratio Distribution")
    axes[1].set_xlabel("Width / Height")
    axes[1].legend()

    sns.boxplot(data=df, x="class", y="brightness", order=config.CLASSES, ax=axes[2])
    axes[2].set_title("Mean Brightness by Emotion")
    axes[2].set_xlabel("Emotion Class")
    axes[2].set_ylabel("Pixel Intensity (0–255)")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_grid(df: pd.DataFrame, out_path: Path, samples_per_class: int = 4) -> None:
    """Save a grid displaying random sample images per class."""
    n_classes = len(config.CLASSES)
    fig, axes = plt.subplots(
        n_classes,
        samples_per_class,
        figsize=(samples_per_class * 2.6, n_classes * 2.6),
    )
    if n_classes == 1:
        axes = np.expand_dims(axes, axis=0)

    train_df = df[df["split"] == "train"] if "train" in df["split"].unique() else df

    for r, cls in enumerate(config.CLASSES):
        subset = train_df[train_df["class"] == cls]["path"].tolist()
        chosen = random.sample(subset, min(samples_per_class, len(subset))) if subset else []
        for c in range(samples_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(chosen):
                with Image.open(chosen[c]) as img:
                    ax.imshow(img.convert("RGB"))
            if c == 0:
                ax.set_title(cls.capitalize(), loc="left", fontsize=12, fontweight="bold")

    fig.suptitle("Sample Training Images by Emotion Class", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    split_dir: Path = config.SPLIT_DATA_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    seed: int = config.SEED,
) -> dict:
    """Execute full EDA report generation."""
    seed_everything(seed)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = collect_metadata(split_dir)
    if df.empty:
        raise RuntimeError(
            f"No split images found in {split_dir}. Run `python -m src.curate_data` first."
        )

    df.to_csv(reports_dir / "eda_metadata.csv", index=False)
    plot_class_balance(df, reports_dir / "eda_class_balance.png")
    plot_image_stats(df, reports_dir / "eda_image_stats.png")
    plot_sample_grid(df, reports_dir / "eda_sample_grid.png")

    class_counts = df["class"].value_counts().to_dict()
    imbalance_ratio = float(max(class_counts.values()) / max(min(class_counts.values()), 1))

    summary = {
        "total_images": int(len(df)),
        "class_counts": {k: int(v) for k, v in sorted(class_counts.items())},
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "imbalance_ratio": round(imbalance_ratio, 3),
        "width_median": float(df["width"].median()),
        "height_median": float(df["height"].median()),
        "aspect_ratio_median": float(df["aspect_ratio"].median()),
        "mean_brightness": float(df["brightness"].mean()),
        "rgb_channel_means_normalized": [
            round(float(df["mean_r"].mean() / 255.0), 4),
            round(float(df["mean_g"].mean() / 255.0), 4),
            round(float(df["mean_b"].mean() / 255.0), 4),
        ],
    }
    save_json(summary, reports_dir / "eda_summary.json")

    print("--- EDA Summary ---")
    print(f"Total images:      {summary['total_images']}")
    print(f"Class counts:      {summary['class_counts']}")
    print(f"Imbalance ratio:   {summary['imbalance_ratio']}")
    print(f"Median size:       {int(summary['width_median'])}x{int(summary['height_median'])} px")
    print(f"Charts saved to:   {reports_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on curated Dog Emotion dataset.")
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    run_eda(split_dir=args.split_dir, reports_dir=args.reports_dir, seed=args.seed)


if __name__ == "__main__":
    main()
