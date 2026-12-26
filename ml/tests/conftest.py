"""Shared test fixtures: isolated registries in a chosen activation state.

`fixtures/registry_evaluated_v1/` is a frozen copy of the registered `gaze_estimator/v1`
metadata (metrics.json, config.yaml, MODEL_CARD.md, copied 2026-12-26) with nothing active.
It has no checkpoint (checkpoints are git-ignored). `registry_in_state` copies it to a temporary
directory, writes a seeded random-weight checkpoint of the registered architecture (so the
version is loadable; these are NOT the real weights), and puts the registry in the requested
state. The "activated" state is reached through `ModelRegistry.set_active`, so the activation
rules (loadable, complete model card) are exercised, never bypassed. Tests never read or write
the real `model_registry/active.json` through these fixtures.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from mba_ml.inference.registry import GAZE, ModelRegistry, build_registered_model

FIXTURES = Path(__file__).with_name("fixtures")
EVALUATED_V1_DIR = FIXTURES / "registry_evaluated_v1"
REGISTRY_STATES = ("empty", "activated")


def make_registry(root: Path, state: str) -> ModelRegistry:
    """An isolated copy of the evaluated v1 registry at `root`, in `state` ('empty' or
    'activated'), with a random-weight checkpoint of the registered architecture."""
    if state not in REGISTRY_STATES:
        raise ValueError(f"unknown registry state {state!r}")
    shutil.copytree(EVALUATED_V1_DIR, root)
    v1 = root / GAZE / "v1"
    config = yaml.safe_load((v1 / "config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(0)
    model = build_registered_model(config, config["arch"])
    torch.save({"state_dict": model.state_dict()}, v1 / "model.pt")
    reg = ModelRegistry(root)
    assert reg.active() == {}, "the frozen fixture must start with nothing active"
    if state == "activated":
        reg.set_active(GAZE, "v1")
    return reg


@pytest.fixture
def registry_in_state(tmp_path):
    """Factory: `registry_in_state("empty")` or `registry_in_state("activated")`."""
    made = []

    def _make(state: str) -> ModelRegistry:
        reg = make_registry(tmp_path / f"registry_{state}_{len(made)}", state)
        made.append(reg)
        return reg

    return _make
