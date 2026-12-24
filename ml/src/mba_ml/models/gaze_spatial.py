"""Run 2 gaze model: frozen ResNet-18 layer4 maps (512x7x7) + small spatial head, no pooling.

`FrozenSpatialGazeModel`: (N, 3, 224, 224) ImageNet-normalised RGB -> (N, 2) pitch, yaw degrees,
the output format of `gaze_net.build_gaze_model`, so it drops into `GazeEstimator`. Channel and
label standardisation are buffers fitted on training participants only.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from mba_ml.models.gaze_frozen import Standardiser

ARCH = "resnet18_frozen_layer4_spatial_head"
MAP_SHAPE = (512, 7, 7)
OUTPUTS = 2


def build_trunk(pretrained: bool = True) -> nn.Module:
    """ResNet-18 up to layer4 (before average pooling); frozen, eval()."""
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    trunk = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
    for p in trunk.parameters():
        p.requires_grad_(False)
    return trunk.eval()


class SpatialHead(nn.Module):
    """1x1 conv 512->C, ReLU, spatial dropout, flatten, dropout, linear->H, ReLU, linear->2."""

    def __init__(
        self,
        conv_channels: int = 64,
        spatial_dropout: float = 0.1,
        dropout: float = 0.3,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.spec = {
            "conv_channels": int(conv_channels),
            "spatial_dropout": float(spatial_dropout),
            "dropout": float(dropout),
            "hidden": int(hidden),
        }
        c, h = int(conv_channels), int(hidden)
        self.net = nn.Sequential(
            nn.Conv2d(MAP_SHAPE[0], c, kernel_size=1),
            nn.ReLU(),
            nn.Dropout2d(spatial_dropout),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c * MAP_SHAPE[1] * MAP_SHAPE[2], h),
            nn.ReLU(),
            nn.Linear(h, OUTPUTS),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SpatialRegressor(nn.Module):
    """Maps (N, 512, 7, 7) -> degrees: channel standardise, head, label de-standardise."""

    def __init__(self, head: SpatialHead, channels: Standardiser, labels: Standardiser) -> None:
        super().__init__()
        self.head, self.channels, self.labels = head, channels, labels

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        z = (maps.float() - self.channels.mean[:, None, None]) / self.channels.std[:, None, None]
        return self.labels.inverse(self.head(z))


class FrozenSpatialGazeModel(nn.Module):
    def __init__(self, trunk: nn.Module, regressor: SpatialRegressor) -> None:
        super().__init__()
        self.trunk, self.regressor = trunk, regressor

    def train(self, mode: bool = True) -> FrozenSpatialGazeModel:
        super().train(mode)
        self.trunk.eval()  # BatchNorm statistics never change
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.trunk(x))


def build_frozen_spatial_model(head_spec: dict, pretrained: bool = False) -> FrozenSpatialGazeModel:
    """Empty model with the inference layout (load a state_dict into it)."""
    regressor = SpatialRegressor(
        SpatialHead(**head_spec),
        Standardiser(torch.zeros(MAP_SHAPE[0]), torch.ones(MAP_SHAPE[0])),
        Standardiser(torch.zeros(OUTPUTS), torch.ones(OUTPUTS)),
    )
    return FrozenSpatialGazeModel(build_trunk(pretrained), regressor).eval()
