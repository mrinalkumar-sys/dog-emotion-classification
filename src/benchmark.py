"""Benchmark 5 pretrained backbones using a fair 2-phase transfer learning schedule.

Phase 1: Freeze backbone features, train classification head.
Phase 2: Unfreeze upper semantic blocks, fine-tune with differential learning rates.

Generates:
- models/<backbone>.pt
- reports/<backbone>_learning_curves.png
- reports/benchmark_results.csv
- reports/benchmark_comparison.png

Usage:
    python -m src.benchmark
    python -m src.benchmark --backbones resnet50 efficientnet_b0 --head-epochs 4 --finetune-epochs 12
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from src import config
from src.dataset import get_dataloaders
from src.models import (
    build_backbone,
    freeze_backbone,
    get_head_and_backbone_params,
    load_model_for_inference,
    unfreeze_top_layers,
)
from src.train_baseline import evaluate_one_epoch, plot_learning_curves, train_one_epoch
from src.utils import (
    EarlyStopping,
    compute_classification_metrics,
    count_parameters,
    get_device,
    load_json,
    predict_loader,
    save_json,
    seed_everything,
)


def train_single_backbone(
    name: str,
    dataloaders: dict,
    class_names: List[str],
    device: torch.device,
    models_dir: Path,
    reports_dir: Path,
    head_epochs: int = config.HEAD_EPOCHS,
    finetune_epochs: int = config.FINETUNE_EPOCHS,
    head_lr: float = config.HEAD_LR,
    finetune_backbone_lr: float = config.FINETUNE_BACKBONE_LR,
    finetune_head_lr: float = config.FINETUNE_HEAD_LR,
    weight_decay: float = config.BENCHMARK_WEIGHT_DECAY,
    patience: int = config.BENCHMARK_PATIENCE,
    pretrained: bool = True,
    seed: int = config.SEED,
) -> dict:
    """Train one pretrained backbone with 2-phase transfer learning."""
    seed_everything(seed)
    use_amp = device.type == "cuda"
    print(f"\n========== Benchmarking: {name} ==========")

    model = build_backbone(name, num_classes=len(class_names), pretrained=pretrained).to(device)
    total_params, _ = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)
    ckpt_path = models_dir / f"{name}.pt"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    start_time = time.perf_counter()

    # Phase 1: Frozen backbone head warmup
    freeze_backbone(model, name)
    head_params, _ = get_head_and_backbone_params(model, name)
    optimizer = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=weight_decay)

    for epoch in range(1, head_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model,
            dataloaders["train"],
            criterion,
            optimizer,
            scaler,
            device,
            use_amp=use_amp,
            freeze_backbone_bn_name=name,
        )
        va_loss, va_acc = evaluate_one_epoch(
            model, dataloaders["val"], criterion, device, use_amp=use_amp
        )
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"[Phase 1 {epoch:02d}/{head_epochs}] "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}"
        )

    # Phase 2: Unfreeze upper semantic blocks and fine-tune gently
    phase_boundary = len(history["train_loss"])
    if finetune_epochs > 0:
        unfreeze_top_layers(model, name)
        head_params, backbone_params = get_head_and_backbone_params(model, name)
        trainable_backbone = [p for p in backbone_params if p.requires_grad]

        optimizer = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": finetune_backbone_lr},
                {"params": head_params, "lr": finetune_head_lr},
            ],
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs)
        stopper = EarlyStopping(patience=patience, mode="min")
        stopper.step(best_val_loss)

        for epoch in range(1, finetune_epochs + 1):
            tr_loss, tr_acc = train_one_epoch(
                model,
                dataloaders["train"],
                criterion,
                optimizer,
                scaler,
                device,
                use_amp=use_amp,
                freeze_backbone_bn_name=name,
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
                f"[Phase 2 {epoch:02d}/{finetune_epochs}] "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
                f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}"
            )
            if stopper.should_stop:
                print(f"Early stopping fine-tuning at epoch {epoch}.")
                break

    train_seconds = time.perf_counter() - start_time
    plot_learning_curves(
        history,
        name,
        reports_dir / f"{name}_learning_curves.png",
        phase_boundary=phase_boundary if finetune_epochs > 0 else None,
    )

    # Evaluate best checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_true, val_pred, _, _ = predict_loader(model, dataloaders["val"], device, use_amp=use_amp)
    test_true, test_pred, _, ms_per_img = predict_loader(model, dataloaders["test"], device, use_amp=use_amp)

    val_metrics = compute_classification_metrics(val_true, val_pred)
    test_metrics = compute_classification_metrics(test_true, test_pred)

    result = {
        "model": name,
        "params": total_params,
        "train_seconds": round(train_seconds, 1),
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
    print(
        f"--> {name}: Test Acc={result['test_accuracy']*100:.2f}% | "
        f"Test F1={result['test_f1_macro']:.4f} | Time={train_seconds:.1f}s"
    )

    # Free CPU/GPU memory before loading next backbone
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def plot_benchmark_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Plot side-by-side Test Accuracy & Macro F1 bar chart."""
    ordered = df.sort_values("test_accuracy", ascending=True)
    y = range(len(ordered))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, len(ordered) * 0.72)))
    bars_acc = ax.barh(
        [i + height / 2 for i in y],
        ordered["test_accuracy"],
        height=height,
        label="Test Accuracy",
        color="#2563eb",
    )
    bars_f1 = ax.barh(
        [i - height / 2 for i in y],
        ordered["test_f1_macro"],
        height=height,
        label="Test Macro F1",
        color="#10b981",
    )

    for bar in bars_acc:
        w = bar.get_width()
        ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w*100:.1f}%", va="center", fontsize=9)
    for bar in bars_f1:
        w = bar.get_width()
        ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

    ax.set_yticks(list(y))
    ax.set_yticklabels(ordered["model"])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score")
    ax.set_title("Model Benchmark Comparison (Held-Out Test Set)")
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_saved_backbone(
    name: str,
    ckpt_path: Path,
    dataloaders: dict,
    class_names: List[str],
    device: torch.device,
) -> dict:
    """Evaluate an already-trained checkpoint without retraining."""
    use_amp = device.type == "cuda"
    model = load_model_for_inference(name, ckpt_path, len(class_names), device)
    total_params, _ = count_parameters(model)

    val_true, val_pred, _, _ = predict_loader(model, dataloaders["val"], device, use_amp=use_amp)
    test_true, test_pred, _, ms_per_img = predict_loader(model, dataloaders["test"], device, use_amp=use_amp)

    val_metrics = compute_classification_metrics(val_true, val_pred)
    test_metrics = compute_classification_metrics(test_true, test_pred)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": name,
        "params": total_params,
        "train_seconds": None,
        "best_val_loss": None,
        "val_accuracy": round(val_metrics["accuracy"], 4),
        "val_f1_macro": round(val_metrics["f1_macro"], 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_f1_macro": round(test_metrics["f1_macro"], 4),
        "test_precision_macro": round(test_metrics["precision_macro"], 4),
        "test_recall_macro": round(test_metrics["recall_macro"], 4),
        "ms_per_image": round(ms_per_img, 3),
        "checkpoint": str(ckpt_path),
    }


def _save_leaderboard(results: List[dict], class_names: List[str], reports_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(results).sort_values("test_f1_macro", ascending=False).reset_index(drop=True)
    csv_path = reports_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    save_json({"results": results, "classes": class_names}, reports_dir / "benchmark_summary.json")
    plot_benchmark_comparison(df, reports_dir / "benchmark_comparison.png")
    return df


def run_benchmark(
    backbones: List[str] = config.BENCHMARK_BACKBONES,
    split_dir: Path = config.SPLIT_DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    head_epochs: int = config.HEAD_EPOCHS,
    finetune_epochs: int = config.FINETUNE_EPOCHS,
    patience: int = config.BENCHMARK_PATIENCE,
    num_workers: int = config.NUM_WORKERS,
    pretrained: bool = True,
    skip_existing: bool = False,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Train and compare all specified backbones."""
    device = get_device()
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataloaders, class_names, _ = get_dataloaders(
        split_dir=split_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    results: List[dict] = []

    # Include BaselineCNN results if already trained
    baseline_json = reports_dir / "baseline_results.json"
    if baseline_json.exists():
        b = load_json(baseline_json)
        results.append(
            {
                "model": b["model"],
                "params": b["params"],
                "train_seconds": None,
                "best_val_loss": b["best_val_loss"],
                "val_accuracy": b["val_accuracy"],
                "val_f1_macro": b["val_f1_macro"],
                "test_accuracy": b["test_accuracy"],
                "test_f1_macro": b["test_f1_macro"],
                "test_precision_macro": b["test_precision_macro"],
                "test_recall_macro": b["test_recall_macro"],
                "ms_per_image": b["ms_per_image"],
                "checkpoint": b["checkpoint"],
            }
        )

    for backbone in backbones:
        ckpt_path = models_dir / f"{backbone}.pt"
        if skip_existing and ckpt_path.exists():
            print(f"\n========== Skipping {backbone} (re-evaluating saved checkpoint) ==========")
            res = evaluate_saved_backbone(backbone, ckpt_path, dataloaders, class_names, device)
            print(
                f"--> {backbone} (cached): Test Acc={res['test_accuracy']*100:.2f}% | "
                f"Test F1={res['test_f1_macro']:.4f}"
            )
        else:
            res = train_single_backbone(
                name=backbone,
                dataloaders=dataloaders,
                class_names=class_names,
                device=device,
                models_dir=models_dir,
                reports_dir=reports_dir,
                head_epochs=head_epochs,
                finetune_epochs=finetune_epochs,
                patience=patience,
                pretrained=pretrained,
                seed=seed,
            )
        results.append(res)
        # Save incrementally after every backbone so interruptions never lose completed rows
        _save_leaderboard(results, class_names, reports_dir)

    df = _save_leaderboard(results, class_names, reports_dir)
    csv_path = reports_dir / "benchmark_results.csv"

    print("\n=== Benchmark Leaderboard ===")
    print(df[["model", "val_accuracy", "test_accuracy", "test_f1_macro", "params", "ms_per_image"]].to_string(index=False))
    print(f"\nSaved leaderboard to {csv_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 5 pretrained PyTorch backbones.")
    parser.add_argument("--backbones", nargs="+", default=config.BENCHMARK_BACKBONES)
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--head-epochs", type=int, default=config.HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.BENCHMARK_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Evaluate existing checkpoints instead of retraining")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    run_benchmark(
        backbones=args.backbones,
        split_dir=args.split_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        batch_size=args.batch_size,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        skip_existing=args.skip_existing,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
