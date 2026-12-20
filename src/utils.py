"""Shared utility helpers for seeding, device selection, metrics, and I/O."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src import config


def seed_everything(seed: int = config.SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute core macro-averaged classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_json(data: dict, path: Path) -> None:
    """Write dictionary to JSON with pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict:
    """Read JSON file into dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run inference over a DataLoader.

    Returns:
        y_true: shape (N,)
        y_pred: shape (N,)
        probs: shape (N, num_classes)
        ms_per_image: average inference latency per image in milliseconds
    """
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    amp_enabled = use_amp and device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.argmax(probs_arr, axis=1)
    ms_per_image = (elapsed / max(len(y_true), 1)) * 1000.0
    return y_true, y_pred, probs_arr, ms_per_image


class EarlyStopping:
    """Stop training when validation loss fails to improve."""

    def __init__(self, patience: int = 6, min_delta: float = 1e-4, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Update tracker. Returns True if current value is a new best."""
        if self.best_score is None:
            self.best_score = value
            self.counter = 0
            return True

        improved = (
            value < self.best_score - self.min_delta
            if self.mode == "min"
            else value > self.best_score + self.min_delta
        )
        if improved:
            self.best_score = value
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
