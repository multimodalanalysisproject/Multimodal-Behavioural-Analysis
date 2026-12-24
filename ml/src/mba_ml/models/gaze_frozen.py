"""Frozen-backbone gaze model (revised, compute-reduced method; GAZE_FROZEN_HEAD_METHOD.md).

ImageNet ResNet-18 with its classifier removed, kept frozen in eval() mode (BatchNorm uses its
ImageNet running statistics), gives a pooled 512-d feature per face crop. A small MLP head maps
standardised features to (pitch, yaw) in degrees, the output format of `gaze_net.build_gaze_model`.

`FrozenGazeModel` bundles backbone, feature standardisation, head and label de-standardisation
into one module: input (N, 3, 224, 224) ImageNet-normalised RGB, output (N, 2) pitch, yaw degrees.
It therefore drops into `GazeEstimator` like the fine-tuned CNN. The standardisation statistics
are buffers fitted on training participants only, and travel with the weights.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

FEATURE_DIM = 512
OUTPUTS = 2  # pitch, yaw
ARCH = "resnet18_frozen_mlp"


def build_backbone(pretrained: bool = True) -> nn.Module:
    """ResNet-18 up to global average pooling; frozen and in eval() mode."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


class GazeHead(nn.Module):
    """MLP on standardised 512-d features; outputs standardised (pitch, yaw)."""

    def __init__(self, hidden: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, self.hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, OUTPUTS),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Standardiser(nn.Module):
    """y = (x - mean) / std with fixed buffers (fitted on training participants only)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        std = torch.as_tensor(std, dtype=torch.float32)
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("std must be finite and positive")
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", std.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std + self.mean


class HeadRegressor(nn.Module):
    """Features (N, 512) -> (pitch, yaw) degrees: standardise, head, de-standardise."""

    def __init__(self, head: GazeHead, features: Standardiser, labels: Standardiser) -> None:
        super().__init__()
        self.head, self.features, self.labels = head, features, labels

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.labels.inverse(self.head(self.features(f)))


class FrozenGazeModel(nn.Module):
    """Image (N, 3, 224, 224), ImageNet-normalised -> (N, 2) pitch, yaw degrees."""

    def __init__(self, backbone: nn.Module, regressor: HeadRegressor) -> None:
        super().__init__()
        self.backbone, self.regressor = backbone, regressor

    def train(self, mode: bool = True) -> FrozenGazeModel:
        super().train(mode)
        self.backbone.eval()  # never update BatchNorm statistics
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.backbone(x))


def build_frozen_gaze_model(hidden: int = 256, dropout: float = 0.0, pretrained: bool = False):
    """Empty model with the inference layout (load a state_dict into it)."""
    regressor = HeadRegressor(
        GazeHead(hidden, dropout),
        Standardiser(torch.zeros(FEATURE_DIM), torch.ones(FEATURE_DIM)),
        Standardiser(torch.zeros(OUTPUTS), torch.ones(OUTPUTS)),
    )
    return FrozenGazeModel(build_backbone(pretrained), regressor).eval()
