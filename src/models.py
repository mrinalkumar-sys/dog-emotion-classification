"""Model architectures: Regularized Baseline CNN, 5 pretrained backbones, and Fused Ensemble.

All models return raw logits of shape (batch_size, num_classes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models

from src import config


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool with optional spatial dropout."""

    def __init__(self, in_ch: int, out_ch: int, dropout2d: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if dropout2d > 0:
            layers.append(nn.Dropout2d(dropout2d))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """Regularized 4-stage CNN baseline trained from scratch."""

    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout2d=0.0),
            ConvBlock(32, 64, dropout2d=0.0),
            ConvBlock(64, 128, dropout2d=0.05),
            ConvBlock(128, 256, dropout2d=0.10),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def _make_head(in_features: int, num_classes: int, dropout: float = 0.35) -> nn.Sequential:
    return nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )


def build_backbone(
    name: str,
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.35,
) -> nn.Module:
    """Instantiate one of the 5 benchmark pretrained backbones with a regularized head."""
    key = name.lower()

    if key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = _make_head(in_features, num_classes, dropout)
        return model

    if key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = _make_head(in_features, num_classes, dropout)
        return model

    if key == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = _make_head(in_features, num_classes, dropout)
        return model

    if key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = _make_head(in_features, num_classes, dropout)
        return model

    if key == "vgg16":
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
        # Global average pooling prevents massive 100M+ FC layers and reduces overfitting
        model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.7),
            nn.Linear(256, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported backbone '{name}'. Choose from: {config.BENCHMARK_BACKBONES}"
    )


def get_head_and_backbone_params(model: nn.Module, name: str) -> Tuple[list, list]:
    """Split model parameters into (head_params, backbone_params)."""
    key = name.lower()
    if key == "resnet50":
        head_modules = [model.fc]
    elif key in {"efficientnet_b0", "mobilenet_v2", "densenet121", "vgg16"}:
        head_modules = [model.classifier]
    elif key == "fused_efficientnet_resnet":
        head_modules = [model.fusion_head]
    elif key == "baseline_cnn":
        head_modules = [model.classifier]
    else:
        raise ValueError(f"Unknown model name: {name}")

    head_ids = {id(p) for m in head_modules for p in m.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def freeze_backbone(model: nn.Module, name: str) -> None:
    """Freeze all backbone parameters while keeping classification head trainable."""
    head_params, backbone_params = get_head_and_backbone_params(model, name)
    for p in backbone_params:
        p.requires_grad = False
    for p in head_params:
        p.requires_grad = True


def unfreeze_top_layers(model: nn.Module, name: str) -> None:
    """Unfreeze upper semantic blocks for Phase 2 fine-tuning."""
    key = name.lower()
    freeze_backbone(model, key)

    if key == "resnet50":
        blocks = [model.layer3, model.layer4, model.fc]
    elif key == "efficientnet_b0":
        blocks = [model.features[-3:], model.classifier]
    elif key == "mobilenet_v2":
        blocks = [model.features[-5:], model.classifier]
    elif key == "densenet121":
        blocks = [model.features.denseblock4, model.features.norm5, model.classifier]
    elif key == "vgg16":
        blocks = [model.features[24:], model.classifier]
    elif key == "fused_efficientnet_resnet":
        blocks = [
            model.eff_features[-3:],
            model.res_layer3,
            model.res_layer4,
            model.fusion_head,
        ]
    else:
        blocks = [model]

    for block in blocks:
        for p in block.parameters():
            p.requires_grad = True


def set_backbone_bn_eval(model: nn.Module, name: str) -> None:
    """Keep backbone BatchNorm running stats frozen during small-batch fine-tuning."""
    key = name.lower()
    head_modules = set()
    if key == "resnet50":
        head_modules = set(model.fc.modules())
    elif key in {"efficientnet_b0", "mobilenet_v2", "densenet121", "vgg16"}:
        head_modules = set(model.classifier.modules())
    elif key == "fused_efficientnet_resnet":
        head_modules = set(model.fusion_head.modules())

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)) and m not in head_modules:
            m.eval()


class FusedEfficientResNet(nn.Module):
    """Feature-level fusion of EfficientNetB0 (1280-d) and ResNet50 (2048-d)."""

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.45,
    ):
        super().__init__()
        eff_weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        eff = models.efficientnet_b0(weights=eff_weights)
        self.eff_features = eff.features
        self.eff_pool = nn.AdaptiveAvgPool2d((1, 1))
        eff_dim = 1280

        res_weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        res = models.resnet50(weights=res_weights)
        self.res_stem = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool)
        self.res_layer1 = res.layer1
        self.res_layer2 = res.layer2
        self.res_layer3 = res.layer3
        self.res_layer4 = res.layer4
        self.res_pool = nn.AdaptiveAvgPool2d((1, 1))
        res_dim = 2048

        self.fusion_head = nn.Sequential(
            nn.BatchNorm1d(eff_dim + res_dim),
            nn.Dropout(dropout),
            nn.Linear(eff_dim + res_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.75),
            nn.Linear(512, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        eff_feat = self.eff_pool(self.eff_features(x)).flatten(1)

        r = self.res_stem(x)
        r = self.res_layer1(r)
        r = self.res_layer2(r)
        r = self.res_layer3(r)
        r = self.res_layer4(r)
        res_feat = self.res_pool(r).flatten(1)
        return eff_feat, res_feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_feat, res_feat = self.extract_features(x)
        fused = torch.cat([eff_feat, res_feat], dim=1)
        return self.fusion_head(fused)

    def load_from_single_checkpoints(
        self,
        efficientnet_ckpt: Path | None,
        resnet_ckpt: Path | None,
        map_location: str = "cpu",
    ) -> None:
        """Warm-start fusion branches from fine-tuned single-backbone checkpoints."""
        if efficientnet_ckpt and efficientnet_ckpt.exists():
            state = torch.load(efficientnet_ckpt, map_location=map_location, weights_only=True)
            eff_state = {
                k.replace("features.", "", 1): v
                for k, v in state.items()
                if k.startswith("features.")
            }
            missing, _ = self.eff_features.load_state_dict(eff_state, strict=False)
            print(f"Loaded EfficientNetB0 branch from {efficientnet_ckpt} (missing={len(missing)})")

        if resnet_ckpt and resnet_ckpt.exists():
            state = torch.load(resnet_ckpt, map_location=map_location, weights_only=True)
            res_map = {
                "conv1.": "res_stem.0.",
                "bn1.": "res_stem.1.",
                "layer1.": "res_layer1.",
                "layer2.": "res_layer2.",
                "layer3.": "res_layer3.",
                "layer4.": "res_layer4.",
            }
            mapped = {}
            for k, v in state.items():
                for old_prefix, new_prefix in res_map.items():
                    if k.startswith(old_prefix):
                        mapped[new_prefix + k[len(old_prefix) :]] = v
                        break
            missing, unexpected = self.load_state_dict(mapped, strict=False)
            res_missing = [k for k in missing if k.startswith("res_")]
            print(
                f"Loaded ResNet50 branch from {resnet_ckpt} "
                f"(loaded={len(mapped)}, res_missing={len(res_missing)}, unexpected={len(unexpected)})"
            )


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the last convolutional block suitable for Grad-CAM."""
    key = name.lower()
    if key == "baseline_cnn":
        return model.features[-1].block[3]
    if key == "resnet50":
        return model.layer4[-1]
    if key == "efficientnet_b0":
        return model.features[-1]
    if key == "mobilenet_v2":
        return model.features[-1]
    if key == "densenet121":
        return model.features.denseblock4
    if key == "vgg16":
        # Last Conv2d in VGG16 features
        return model.features[28]
    if key == "fused_efficientnet_resnet":
        # ResNet50 final residual block gives crisp 7x7 spatial maps
        return model.res_layer4[-1]
    raise ValueError(f"Grad-CAM target layer not defined for '{name}'")


def load_model_for_inference(
    name: str,
    checkpoint_path: Path,
    num_classes: int = config.NUM_CLASSES,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate model architecture and load checkpoint weights."""
    key = name.lower()
    if key == "baseline_cnn":
        model = BaselineCNN(num_classes=num_classes)
    elif key == "fused_efficientnet_resnet":
        model = FusedEfficientResNet(num_classes=num_classes, pretrained=False)
    else:
        model = build_backbone(key, num_classes=num_classes, pretrained=False)

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
