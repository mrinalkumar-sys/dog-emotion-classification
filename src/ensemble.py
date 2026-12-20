"""Fused EfficientNetB0 + ResNet50 ensemble training and soft-voting comparison.

Compares two ensemble strategies on the exact same held-out test split:
1. Feature-level fusion (FusedEfficientResNet): concatenates pooled EfficientNetB0
   and ResNet50 embeddings into a shared regularized classification head.
2. Probability-level soft voting: P = w * P_resnet50 + (1 - w) * P_efficientnet_b0,
   with weight w tuned strictly on the validation set.

Usage:
    python -m src.ensemble
    python -m src.ensemble --head-epochs 6 --finetune-epochs 12 --batch-size 12
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src import config
from src.dataset import get_dataloaders
from src.models import (
    FusedEfficientResNet,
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
    predict_loader,
    save_json,
    seed_everything,
)


def tune_soft_vote_weight(
    val_true: np.ndarray,
    val_probs_res: np.ndarray,
    val_probs_eff: np.ndarray,
    out_path: Path,
) -> float:
    """Grid-search optimal ResNet50 weight w in [0, 1] using validation F1 & accuracy."""
    weights = np.linspace(0.0, 1.0, 21)
    accs = []
    f1s = []
    best_w = 0.5
    best_score = -1.0

    for w in weights:
        probs = w * val_probs_res + (1.0 - w) * val_probs_eff
        preds = np.argmax(probs, axis=1)
        m = compute_classification_metrics(val_true, preds)
        accs.append(m["accuracy"])
        f1s.append(m["f1_macro"])
        score = 0.5 * m["f1_macro"] + 0.5 * m["accuracy"]
        if score > best_score:
            best_score = score
            best_w = float(w)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(weights, accs, marker="o", label="Val Accuracy", linewidth=2)
    ax.plot(weights, f1s, marker="s", label="Val Macro F1", linewidth=2)
    ax.axvline(best_w, color="#ef4444", linestyle="--", label=f"Best w={best_w:.2f}")
    ax.set_xlabel("ResNet50 Weight (w)  [EfficientNetB0 = 1 - w]")
    ax.set_ylabel("Validation Score")
    ax.set_title("Soft-Voting Weight Tuning (Validation Set Only)")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return best_w


def train_fused_model(
    dataloaders: dict,
    class_names: List[str],
    device: torch.device,
    models_dir: Path,
    reports_dir: Path,
    head_epochs: int = config.FUSION_HEAD_EPOCHS,
    finetune_epochs: int = config.FUSION_FINETUNE_EPOCHS,
    patience: int = config.FUSION_PATIENCE,
    init_from_benchmark: bool = True,
    pretrained: bool = True,
    seed: int = config.SEED,
) -> dict:
    """Train feature-level FusedEfficientResNet model."""
    seed_everything(seed)
    use_amp = device.type == "cuda"
    model_name = "fused_efficientnet_resnet"
    print(f"\n========== Training {model_name} (device={device}, AMP={use_amp}) ==========")

    model = FusedEfficientResNet(num_classes=len(class_names), pretrained=pretrained)
    if init_from_benchmark:
        model.load_from_single_checkpoints(
            efficientnet_ckpt=models_dir / "efficientnet_b0.pt",
            resnet_ckpt=models_dir / "resnet50.pt",
            map_location="cpu",
        )
    model = model.to(device)
    total_params, _ = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)
    ckpt_path = models_dir / f"{model_name}.pt"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")

    # Phase 1: Train fusion head with both backbones frozen
    freeze_backbone(model, model_name)
    head_params, _ = get_head_and_backbone_params(model, model_name)
    optimizer = torch.optim.AdamW(
        head_params, lr=config.FUSION_HEAD_LR, weight_decay=config.BENCHMARK_WEIGHT_DECAY
    )

    for epoch in range(1, head_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model,
            dataloaders["train"],
            criterion,
            optimizer,
            scaler,
            device,
            use_amp=use_amp,
            freeze_backbone_bn_name=model_name,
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
            f"[Fusion Phase 1 {epoch:02d}/{head_epochs}] "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}"
        )

    # Phase 2: Joint gentle fine-tuning of upper blocks + fusion head
    phase_boundary = len(history["train_loss"])
    if finetune_epochs > 0:
        unfreeze_top_layers(model, model_name)
        head_params, backbone_params = get_head_and_backbone_params(model, model_name)
        trainable_backbone = [p for p in backbone_params if p.requires_grad]

        optimizer = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": config.FUSION_BACKBONE_LR},
                {"params": head_params, "lr": config.FUSION_HEAD_LR * 0.25},
            ],
            weight_decay=config.BENCHMARK_WEIGHT_DECAY,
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
                freeze_backbone_bn_name=model_name,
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
                f"[Fusion Phase 2 {epoch:02d}/{finetune_epochs}] "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
                f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}"
            )
            if stopper.should_stop:
                print(f"Early stopping fusion fine-tuning at epoch {epoch}.")
                break

    plot_learning_curves(
        history,
        "Fused EfficientNetB0 + ResNet50",
        reports_dir / "fusion_learning_curves.png",
        phase_boundary=phase_boundary if finetune_epochs > 0 else None,
    )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_true, val_pred, _, _ = predict_loader(model, dataloaders["val"], device, use_amp=use_amp)
    test_true, test_pred, _, ms_per_img = predict_loader(model, dataloaders["test"], device, use_amp=use_amp)

    val_metrics = compute_classification_metrics(val_true, val_pred)
    test_metrics = compute_classification_metrics(test_true, test_pred)

    return {
        "model": model_name,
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


def evaluate_soft_voting(
    dataloaders: dict,
    class_names: List[str],
    device: torch.device,
    models_dir: Path,
    reports_dir: Path,
) -> dict | None:
    """Evaluate probability-level soft voting if both single checkpoints exist."""
    res_ckpt = models_dir / "resnet50.pt"
    eff_ckpt = models_dir / "efficientnet_b0.pt"
    if not (res_ckpt.exists() and eff_ckpt.exists()):
        print("Skipping soft voting (requires models/resnet50.pt and models/efficientnet_b0.pt).")
        return None

    res_model = load_model_for_inference("resnet50", res_ckpt, len(class_names), device)
    eff_model = load_model_for_inference("efficientnet_b0", eff_ckpt, len(class_names), device)

    val_true, _, val_probs_res, _ = predict_loader(res_model, dataloaders["val"], device)
    _, _, val_probs_eff, _ = predict_loader(eff_model, dataloaders["val"], device)

    best_w = tune_soft_vote_weight(
        val_true,
        val_probs_res,
        val_probs_eff,
        reports_dir / "ensemble_weight_tuning.png",
    )

    test_true, res_pred, test_probs_res, ms_res = predict_loader(res_model, dataloaders["test"], device)
    _, eff_pred, test_probs_eff, ms_eff = predict_loader(eff_model, dataloaders["test"], device)

    ens_probs = best_w * test_probs_res + (1.0 - best_w) * test_probs_eff
    ens_pred = np.argmax(ens_probs, axis=1)

    res_m = compute_classification_metrics(test_true, res_pred)
    eff_m = compute_classification_metrics(test_true, eff_pred)
    ens_m = compute_classification_metrics(test_true, ens_pred)

    # Error correction counts relative to ResNet50
    res_correct = res_pred == test_true
    ens_correct = ens_pred == test_true
    fixed = int(np.sum((~res_correct) & ens_correct))
    introduced = int(np.sum(res_correct & (~ens_correct)))

    return {
        "model": "soft_vote_resnet50_efficientnet_b0",
        "resnet50_weight": round(best_w, 3),
        "efficientnet_b0_weight": round(1.0 - best_w, 3),
        "resnet50_test_accuracy": round(res_m["accuracy"], 4),
        "efficientnet_b0_test_accuracy": round(eff_m["accuracy"], 4),
        "test_accuracy": round(ens_m["accuracy"], 4),
        "test_f1_macro": round(ens_m["f1_macro"], 4),
        "test_precision_macro": round(ens_m["precision_macro"], 4),
        "test_recall_macro": round(ens_m["recall_macro"], 4),
        "errors_fixed_vs_resnet50": fixed,
        "errors_introduced_vs_resnet50": introduced,
        "ms_per_image": round(ms_res + ms_eff, 3),
    }


def run_ensemble(
    split_dir: Path = config.SPLIT_DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    batch_size: int = config.FUSION_BATCH_SIZE,
    head_epochs: int = config.FUSION_HEAD_EPOCHS,
    finetune_epochs: int = config.FUSION_FINETUNE_EPOCHS,
    patience: int = config.FUSION_PATIENCE,
    num_workers: int = config.NUM_WORKERS,
    init_from_benchmark: bool = True,
    pretrained: bool = True,
    seed: int = config.SEED,
) -> dict:
    """Train feature-fused ensemble and evaluate soft-voting ensemble."""
    device = get_device()
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataloaders, class_names, _ = get_dataloaders(
        split_dir=split_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    fused_result = train_fused_model(
        dataloaders=dataloaders,
        class_names=class_names,
        device=device,
        models_dir=models_dir,
        reports_dir=reports_dir,
        head_epochs=head_epochs,
        finetune_epochs=finetune_epochs,
        patience=patience,
        init_from_benchmark=init_from_benchmark,
        pretrained=pretrained,
        seed=seed,
    )

    soft_vote_result = evaluate_soft_voting(
        dataloaders=dataloaders,
        class_names=class_names,
        device=device,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    summary = {
        "classes": class_names,
        "feature_fusion": fused_result,
        "soft_voting": soft_vote_result,
    }
    save_json(summary, reports_dir / "ensemble_results.json")

    print("\n=== Ensemble Results (Held-Out Test Set) ===")
    print(
        f"Feature Fusion (EfficientNetB0+ResNet50): "
        f"Acc={fused_result['test_accuracy']*100:.2f}% | F1={fused_result['test_f1_macro']:.4f}"
    )
    if soft_vote_result:
        print(
            f"Soft Vote (w_res={soft_vote_result['resnet50_weight']:.2f}): "
            f"Acc={soft_vote_result['test_accuracy']*100:.2f}% | F1={soft_vote_result['test_f1_macro']:.4f} | "
            f"Fixed={soft_vote_result['errors_fixed_vs_resnet50']} Introduced={soft_vote_result['errors_introduced_vs_resnet50']}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fused EfficientNetB0+ResNet50 ensemble.")
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--batch-size", type=int, default=config.FUSION_BATCH_SIZE)
    parser.add_argument("--head-epochs", type=int, default=config.FUSION_HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=config.FUSION_FINETUNE_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.FUSION_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--no-init-from-benchmark", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    run_ensemble(
        split_dir=args.split_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        batch_size=args.batch_size,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        init_from_benchmark=not args.no_init_from_benchmark,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
