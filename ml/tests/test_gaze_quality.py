"""The approved gaze-quality rules (GAZE_QUALITY_REPORT.md section 8, D1-D4)."""

import json

import numpy as np
import pytest

from mba_ml.data.multitpc import TurnOnsetConfig
from mba_ml.features.eye.gaze import MAX_VELOCITY_DEG_S
from mba_ml.features.eye.gaze_quality import (
    CONTEXT_FRAMES,
    context_degraded,
    in_primary_comparison,
    recording_category,
    rules_summary,
    usable_points,
)


def test_context_is_the_task_c_context_and_the_velocity_limit_is_unchanged():
    cfg = TurnOnsetConfig()
    assert CONTEXT_FRAMES == round(cfg.context_s * cfg.fps) == 240
    assert MAX_VELOCITY_DEG_S == 1000.0


@pytest.mark.parametrize(
    ("unusable", "degraded"), [(0, False), (11, False), (12, False), (13, True)]
)
def test_context_rule_more_than_five_percent_is_degraded(unusable, degraded):
    assert bool(context_degraded(unusable)) is degraded


def test_model_side_selection_agrees_with_the_count_rule_for_every_count():
    unusable = np.arange(CONTEXT_FRAMES + 1)
    fraction = (CONTEXT_FRAMES - unusable) / CONTEXT_FRAMES  # as causal_gaze computes it
    assert (usable_points(fraction) == ~context_degraded(unusable)).all()
    assert usable_points(fraction).sum() == 13  # 0 to 12 unusable frames


@pytest.mark.parametrize(
    ("degraded", "points", "label"),
    [
        (0, 100, "suitable"),
        (10, 100, "suitable"),
        (2001, 20000, "questionable"),  # 10.005%: no rounding to 10%
        (11, 100, "questionable"),
        (50, 100, "questionable"),
        (51, 100, "unsuitable"),
        (0, 0, "unsuitable"),
    ],
)
def test_recording_category_from_degraded_points(degraded, points, label):
    assert recording_category(degraded, points) == label


def test_primary_comparison_keeps_questionable_and_drops_unsuitable():
    assert in_primary_comparison("suitable")
    assert in_primary_comparison("questionable")
    assert not in_primary_comparison("unsuitable")


def test_rules_summary_is_plain_json():
    summary = rules_summary()
    assert json.loads(json.dumps(summary)) == summary
    assert summary["max_context_unusable"] == 0.05
