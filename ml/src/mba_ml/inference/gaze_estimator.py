"""Gaze CNN inference on normalised face crops, compatible with the model registry.

- `GazeEstimator.from_registry` loads only a registered, evaluated version
  (`ModelRegistry.load_gaze_estimator` refuses anything else), so an untrained model cannot reach
  a real pipeline.
- `GazeEstimator(model, params)` wraps any model; tests use random weights this way. The `source`
  string records what was wrapped, and is copied into every pipeline report.
- Pixel preprocessing is exactly the training loader's (`gaze_data.GazeCropDataset` without
  augmentation): uint8 RGB -> [0, 1] -> ImageNet mean/std, CHW. A test pins the equality.
- Normalisation parameters must match the crops the model was trained on. They come from the
  registered version's config.yaml (`normalisation`) when present, otherwise from V1 in the
  decisions file, and a crop of the wrong size is rejected.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from mba_ml.features.eye.mpiifacegaze_crops import DECISIONS_PATH, approved_params, load_json
from mba_ml.features.eye.mpiifacegaze_prep import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NormalizationParams,
)
from mba_ml.inference.registry import FILES, GAZE, ModelRegistry


def recorded_params(decisions_path: Path = DECISIONS_PATH) -> NormalizationParams:
    """V1 normalisation parameters from the decisions file (whatever its approval status)."""
    params, undistort = approved_params(load_json(decisions_path))
    if undistort:
        raise NotImplementedError("V1 with undistortion is not supported by the webcam pipeline")
    return params


class GazeEstimator:
    def __init__(
        self,
        model: nn.Module,
        params: NormalizationParams | None = None,
        device: str | torch.device = "cpu",
        source: str = "unregistered model",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.params = params or recorded_params()
        self.source = source
        self._mean = torch.from_numpy(IMAGENET_MEAN)[:, None, None].to(self.device)
        self._std = torch.from_numpy(IMAGENET_STD)[:, None, None].to(self.device)

    @classmethod
    def from_registry(
        cls,
        registry: ModelRegistry | None = None,
        version: str | None = None,
        device: str | torch.device = "cpu",
    ) -> GazeEstimator:
        registry = registry or ModelRegistry()
        model, info = registry.load_gaze_estimator(version, device)
        config = yaml.safe_load((info.path / FILES["config"]).read_text(encoding="utf-8"))
        norm = (config or {}).get("normalisation")
        params = (
            NormalizationParams(
                float(norm["focal_px"]), float(norm["distance_mm"]), int(norm["size_px"])
            )
            if norm
            else recorded_params()
        )
        return cls(model, params, device, source=f"registry:{GAZE}/{info.version}")

    def preprocess(self, crops_rgb: np.ndarray) -> torch.Tensor:
        """(N, S, S, 3) or (S, S, 3) uint8 RGB -> (N, 3, S, S) float tensor, training's scaling."""
        x = np.asarray(crops_rgb)
        if x.ndim == 3:
            x = x[None]
        s = self.params.size_px
        if x.dtype != np.uint8 or x.ndim != 4 or x.shape[1:] != (s, s, 3):
            raise ValueError(
                f"expected uint8 crops of shape (N, {s}, {s}, 3), got {x.dtype} {x.shape}"
            )
        t = torch.from_numpy(np.ascontiguousarray(x)).to(self.device).permute(0, 3, 1, 2)
        return (t.float() / 255.0 - self._mean) / self._std

    @torch.no_grad()
    def predict(self, crops_rgb: np.ndarray) -> np.ndarray:
        """(N, 2) pitch, yaw in degrees, normalised camera frame."""
        out = self.model(self.preprocess(crops_rgb))
        return out.detach().cpu().numpy().astype(np.float64)
