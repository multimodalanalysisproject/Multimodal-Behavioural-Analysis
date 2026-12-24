"""Gaze CNN (TECHNOLOGY_DECISIONS.md: ResNet-18 on MPS): regression to (pitch, yaw) in degrees.

Input: (N, 3, 224, 224) float, ImageNet-normalised RGB face crops
(PREPROCESSING_STRATEGY.md §1.4-1.5).
Output: (N, 2) pitch and yaw in degrees in the normalised camera frame.

`pretrained=True` loads the torchvision ImageNet weights, which may need a download; tests always
use `pretrained=False`.
"""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ARCHITECTURES = ("resnet18",)
OUTPUTS = 2  # pitch, yaw


def build_gaze_model(arch: str = "resnet18", pretrained: bool = False) -> nn.Module:
    """ResNet-18 with its classifier replaced by a 2-output linear regression head."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"arch must be one of {ARCHITECTURES}")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, OUTPUTS)
    return model
