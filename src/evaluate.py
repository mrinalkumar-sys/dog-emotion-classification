"""Deep evaluation, error analysis, confusion matrices, and Grad-CAM explainability.

Generates:
- reports/classification_reports.json
- reports/confusion_matrices.png
- reports/per_class_f1.png
- reports/error_gallery.png
- reports/gradcam/<model>_gradcam_grid.png

Usage:
    python -m src.evaluate
    python -m src.evaluate --gradcam-model fused_efficientnet_resnet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.dataset import build_transforms, get_dataloaders
from src.models import get_gradcam_target_layer, load_model_for_inference
from src.utils import get_device, predict_loader, save_json


class GradCAM:
    """Minimal pure-PyTorch Grad-CAM implementation."""

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> Tuple[np.ndarray, int, float]:
        """Return (cam_heatmap_0_to_1, target_class_idx, confidence)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, class_idx].item())

        score = logits[0, class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam)
        cam_np = cam.cpu().numpy()
        cam_max = cam_np.max()
        if cam_max > 1e-8:
            cam_np = cam_np / cam_max
        return cam_np, class_idx, confidence

    def close(self) -> None:
        self._fwd_handle.remove()


def overlay_gradcam(rgb_image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    h, w = rgb_image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * heatmap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def plot_confusion_matrices(
    preds_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Plot normalized confusion matrices side by side."""
    n = len(preds_map)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.4))
    if n == 1:
        axes = [axes]

    for ax, (model_name, (y_true, y_pred)) in zip(axes, preds_map.items()):
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=(ax is axes[-1]),
            ax=ax,
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("Normalized Confusion Matrices (Test Set)", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(
    reports: Dict[str, dict],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Grouped bar chart comparing per-class F1 scores across models."""
    rows = []
    for model_name, rep in reports.items():
        for cls in class_names:
            rows.append(
                {
                    "model": model_name,
                    "class": cls,
                    "f1": rep[cls]["f1-score"],
                }
            )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=df, x="class", y="f1", hue="model", order=class_names, ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Emotion Class")
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Class F1 Comparison Across Models")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_gallery(
    samples: List[Tuple[str, int]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    model_name: str,
    out_path: Path,
    max_items: int = 8,
) -> None:
    """Display highest-confidence misclassified test images for error analysis."""
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        print(f"No misclassifications for {model_name}; skipping error gallery.")
        return

    wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
    top_wrong = wrong_indices[np.argsort(-wrong_conf)[:max_items]]

    cols = 4
    rows = int(np.ceil(len(top_wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.1))
    axes_flat = np.asarray(axes).reshape(-1)

    for ax in axes_flat:
        ax.axis("off")

    for ax, idx in zip(axes_flat, top_wrong):
        img_path = samples[idx][0]
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        t_lbl = class_names[y_true[idx]]
        p_lbl = class_names[y_pred[idx]]
        conf = probs[idx, y_pred[idx]]
        ax.set_title(f"True: {t_lbl}\nPred: {p_lbl} ({conf*100:.0f}%)", fontsize=9, color="#b91c1c")

    fig.suptitle(f"Top Misclassifications — {model_name}", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_grid(
    model_name: str,
    checkpoint_path: Path,
    samples: List[Tuple[str, int]],
    class_names: List[str],
    device: torch.device,
    out_path: Path,
    max_samples: int = 4,
) -> None:
    """Generate Grad-CAM side-by-side grid (Original | Grad-CAM Overlay)."""
    model = load_model_for_inference(model_name, checkpoint_path, len(class_names), device)
    target_layer = get_gradcam_target_layer(model, model_name)
    cam_engine = GradCAM(model, target_layer)
    _, eval_tf = build_transforms(config.IMAGE_SIZE)

    chosen = samples[:max_samples]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(6.2, 3.0 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for r, (img_path, true_idx) in enumerate(chosen):
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                rgb_resized = np.asarray(rgb.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
                tensor = eval_tf(rgb).unsqueeze(0).to(device)

            cam, pred_idx, conf = cam_engine.generate(tensor)
            overlay = overlay_gradcam(rgb_resized, cam)

            axes[r, 0].imshow(rgb_resized)
            axes[r, 0].set_title(f"True: {class_names[true_idx]}", fontsize=10)
            axes[r, 0].axis("off")

            color = "#15803d" if pred_idx == true_idx else "#b91c1c"
            axes[r, 1].imshow(overlay)
            axes[r, 1].set_title(
                f"Grad-CAM Pred: {class_names[pred_idx]} ({conf*100:.0f}%)",
                fontsize=10,
                color=color,
            )
            axes[r, 1].axis("off")
    finally:
        cam_engine.close()

    fig.suptitle(f"Grad-CAM Explainability — {model_name}", fontsize=13, y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    split_dir: Path = config.SPLIT_DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    gradcam_model: str | None = None,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> dict:
    """Evaluate all available saved models and generate analytics visuals."""
    device = get_device()
    reports_dir.mkdir(parents=True, exist_ok=True)
    gradcam_dir = reports_dir / "gradcam"
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    dataloaders, class_names, image_datasets = get_dataloaders(
        split_dir=split_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_samples = image_datasets["test"].samples

    candidate_names = [
        "baseline_cnn",
        *config.BENCHMARK_BACKBONES,
        "fused_efficientnet_resnet",
    ]
    available = [
        (name, models_dir / f"{name}.pt")
        for name in candidate_names
        if (models_dir / f"{name}.pt").exists()
    ]
    if not available:
        raise FileNotFoundError(
            f"No model checkpoints found in {models_dir}. Train a model first."
        )

    reports: Dict[str, dict] = {}
    preds_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    probs_map: Dict[str, np.ndarray] = {}

    for name, ckpt in available:
        model = load_model_for_inference(name, ckpt, len(class_names), device)
        y_true, y_pred, probs, _ = predict_loader(model, dataloaders["test"], device)
        rep = classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        reports[name] = rep
        preds_map[name] = (y_true, y_pred)
        probs_map[name] = probs

        print(f"\n--- {name} ---")
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=class_names,
                digits=3,
                zero_division=0,
            )
        )
        del model

    save_json(reports, reports_dir / "classification_reports.json")

    # Select up to 3 representative models for clean side-by-side confusion matrices
    preferred_cm = ["baseline_cnn", "resnet50", "efficientnet_b0", "fused_efficientnet_resnet"]
    cm_subset = {k: preds_map[k] for k in preferred_cm if k in preds_map}
    if not cm_subset:
        cm_subset = dict(list(preds_map.items())[:3])
    plot_confusion_matrices(cm_subset, class_names, reports_dir / "confusion_matrices.png")
    plot_per_class_f1(reports, class_names, reports_dir / "per_class_f1.png")

    # Pick best model by macro F1 for error gallery & Grad-CAM (unless explicitly specified)
    best_name = max(reports.keys(), key=lambda n: reports[n]["macro avg"]["f1-score"])
    chosen_cam_name = gradcam_model if gradcam_model in preds_map else best_name
    y_true_best, y_pred_best = preds_map[chosen_cam_name]
    plot_error_gallery(
        test_samples,
        y_true_best,
        y_pred_best,
        probs_map[chosen_cam_name],
        class_names,
        chosen_cam_name,
        reports_dir / "error_gallery.png",
    )

    # Pick one test sample per class for Grad-CAM grid
    per_class_samples: List[Tuple[str, int]] = []
    seen_cls = set()
    for s in test_samples:
        if s[1] not in seen_cls:
            per_class_samples.append(s)
            seen_cls.add(s[1])
        if len(per_class_samples) == len(class_names):
            break

    save_gradcam_grid(
        chosen_cam_name,
        models_dir / f"{chosen_cam_name}.pt",
        per_class_samples,
        class_names,
        device,
        gradcam_dir / f"{chosen_cam_name}_gradcam_grid.png",
        max_samples=len(per_class_samples),
    )

    print(f"Evaluation artifacts saved to {reports_dir}")
    return {"best_model": best_name, "evaluated_models": list(reports.keys())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models and generate Grad-CAM.")
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--gradcam-model", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    args = parser.parse_args()

    run_evaluation(
        split_dir=args.split_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        gradcam_model=args.gradcam_model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
