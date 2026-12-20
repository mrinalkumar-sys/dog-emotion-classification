"""Shared training helpers and CLI to train the regularized BaselineCNN from scratch.

Usage:
    python -m src.train_baseline
    python -m src.train_baseline --epochs 40 --batch-size 16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from src import config
from src.dataset import get_dataloaders
from src.models import BaselineCNN, set_backbone_bn_eval
from src.utils import (
    EarlyStopping,
    compute_classification_metrics,
    count_parameters,
    get_device,
    predict_loader,
    save_json,
    seed_everything,
)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
    freeze_backbone_bn_name: Optional[str] = None,
) -> Tuple[float, float]:
    """Run one training epoch and return (avg_loss, accuracy)."""
    model.train()
    if freeze_backbone_bn_name:
        set_backbone_bn_eval(model, freeze_backbone_bn_name)

    amp_enabled = use_amp and device.type == "cuda"
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float]:
    """Evaluate model on a validation loader and return (avg_loss, accuracy)."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


def plot_learning_curves(
    history: Dict[str, List[float]],
    title: str,
    out_path: Path,
    phase_boundary: Optional[int] = None,
) -> None:
    """Plot train/val loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    if phase_boundary:
        axes[0].axvline(phase_boundary + 0.5, color="#64748b", linestyle="--", label="Fine-tune start")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", linewidth=2)
    if phase_boundary:
        axes[1].axvline(phase_boundary + 0.5, color="#64748b", linestyle="--", label="Fine-tune start")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_baseline(
    split_dir: Path = config.SPLIT_DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    epochs: int = config.BASELINE_EPOCHS,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    lr: float = config.BASELINE_LR,
    weight_decay: float = config.BASELINE_WEIGHT_DECAY,
    patience: int = config.BASELINE_PATIENCE,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
) -> dict:
    """Train BaselineCNN from scratch and record test metrics."""
    seed_everything(seed)
    device = get_device()
    use_amp = device.type == "cuda"
    print(f"Training BaselineCNN on device={device} (AMP={use_amp})")

    dataloaders, class_names, _ = get_dataloaders(
        split_dir=split_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = BaselineCNN(num_classes=len(class_names)).to(device)
    total_params, _ = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)
    stopper = EarlyStopping(patience=patience, mode="min")

    ckpt_path = models_dir / "baseline_cnn.pt"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")

    for epoch in tqdm(range(1, epochs + 1), desc="BaselineCNN"):
        tr_loss, tr_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, scaler, device, use_amp=use_amp
        )
        va_loss, va_acc = evaluate_one_epoch(
            model, dataloaders["val"], criterion, device, use_amp=use_amp
        )
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if stopper.step(va_loss):
            best_val_loss = va_loss
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.3f}"
        )
        if stopper.should_stop:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    plot_learning_curves(history, "BaselineCNN", reports_dir / "baseline_learning_curves.png")

    # Evaluate best checkpoint on held-out val & test sets
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_true, val_pred, _, _ = predict_loader(model, dataloaders["val"], device, use_amp=use_amp)
    test_true, test_pred, _, ms_per_img = predict_loader(model, dataloaders["test"], device, use_amp=use_amp)

    val_metrics = compute_classification_metrics(val_true, val_pred)
    test_metrics = compute_classification_metrics(test_true, test_pred)

    result = {
        "model": "baseline_cnn",
        "classes": class_names,
        "params": total_params,
        "best_val_loss": round(best_val_loss, 5),
        "val_accuracy": round(val_metrics["accuracy"], 4),
        "val_f1_macro": round(val_metrics["f1_macro"], 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_f1_macro": round(test_metrics["f1_macro"], 4),
        "test_precision_macro": round(test_metrics["precision_macro"], 4),
        "test_recall_macro": round(test_metrics["recall_macro"], 4),
        "ms_per_image": round(ms_per_img, 3),
        "checkpoint": str(ckpt_path),
    }
    save_json(result, reports_dir / "baseline_results.json")

    print("\n--- BaselineCNN Test Results ---")
    print(f"Test Accuracy: {result['test_accuracy'] * 100:.2f}%")
    print(f"Test F1 Macro: {result['test_f1_macro']:.4f}")
    print(f"Parameters:    {total_params:,}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train regularized BaselineCNN.")
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--epochs", type=int, default=config.BASELINE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.BASELINE_LR)
    parser.add_argument("--patience", type=int, default=config.BASELINE_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    train_baseline(
        split_dir=args.split_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
