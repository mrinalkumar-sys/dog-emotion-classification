"""Central configuration for paths, hyperparameters, and model settings."""

import os
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
SPLIT_DATA_DIR = DATA_DIR / "split"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
GRADCAM_DIR = REPORTS_DIR / "gradcam"

# Target emotion classes (matched case-insensitively during curation)
CLASSES = ["angry", "happy", "relaxed", "sad"]
NUM_CLASSES = len(CLASSES)

# Reproducibility
SEED = 42

# Dataset curation thresholds
MIN_IMAGE_SIZE = 64          # Minimum width and height in pixels
PHASH_THRESHOLD = 4          # Hamming distance <= threshold treated as near-duplicate
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Image & training defaults (tuned for 4 GB VRAM GPUs such as RTX 3050 Laptop)
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_BATCH_SIZE = 16
# Use 0 workers on Windows by default to avoid duplicating PyTorch/OpenBLAS RAM per worker.
NUM_WORKERS = 0 if os.name == "nt" else 2

# Baseline CNN defaults
BASELINE_EPOCHS = 60
BASELINE_LR = 1.5e-3
BASELINE_WEIGHT_DECAY = 1e-4
BASELINE_PATIENCE = 10

# Transfer learning benchmark defaults (2-phase: frozen head -> fine-tuning)
BENCHMARK_BACKBONES = [
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v2",
    "densenet121",
    "vgg16",
]
HEAD_EPOCHS = 6
HEAD_LR = 1e-3
FINETUNE_EPOCHS = 18
FINETUNE_BACKBONE_LR = 1e-5
FINETUNE_HEAD_LR = 1e-4
BENCHMARK_WEIGHT_DECAY = 1e-4
BENCHMARK_PATIENCE = 6

# Fused EfficientNetB0 + ResNet50 defaults
FUSION_BATCH_SIZE = 12
FUSION_HEAD_EPOCHS = 6
FUSION_FINETUNE_EPOCHS = 14
FUSION_HEAD_LR = 5e-4
FUSION_BACKBONE_LR = 1e-5
FUSION_PATIENCE = 6

# Ensure output directories exist at import time
for _d in (RAW_DATA_DIR, CLEANED_DATA_DIR, SPLIT_DATA_DIR, MODELS_DIR, REPORTS_DIR, GRADCAM_DIR):
    _d.mkdir(parents=True, exist_ok=True)
