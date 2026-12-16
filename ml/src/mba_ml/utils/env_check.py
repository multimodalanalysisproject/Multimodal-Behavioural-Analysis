"""Environment check for the ML stack.

Imports every core ML library, reports its version, and runs a tiny real
operation with each one, so we know the library actually works rather than
just imports. Run with:

    uv run python -m mba_ml.utils.env_check
"""

from __future__ import annotations

import importlib
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class CheckResult:
    name: str
    ok: bool
    version: str
    detail: str


def _version(module_name: str) -> str:
    module = importlib.import_module(module_name)
    return str(getattr(module, "__version__", "unknown"))


def _check_numpy() -> str:
    import numpy as np

    return f"dot={float(np.dot(np.arange(3), np.arange(3)))}"


def _check_scipy() -> str:
    import numpy as np
    from scipy import signal

    b, a = signal.butter(2, 0.25)
    y = signal.filtfilt(b, a, np.ones(32))
    return f"butter/filtfilt ok, mean={y.mean():.3f}"


def _check_pandas() -> str:
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3]})
    return f"rows={len(df)}"


def _check_sklearn() -> str:
    import numpy as np
    from sklearn.model_selection import GroupKFold

    groups = np.repeat(np.arange(4), 3)
    folds = list(GroupKFold(n_splits=2).split(np.zeros(12), groups=groups))
    return f"GroupKFold folds={len(folds)}"


def _check_torch() -> str:
    import torch

    mps = torch.backends.mps.is_available()
    device = "mps" if mps else "cpu"
    x = torch.ones(2, 2, device=device)
    y = (x @ x).sum().item()
    return f"device={device}, mps_available={mps}, matmul_sum={y}"


def _check_torchvision() -> str:
    from torchvision.models import resnet18

    model = resnet18(weights=None)  # no download; architecture check only
    params = sum(p.numel() for p in model.parameters())
    return f"resnet18 params={params}"


def _check_cv2() -> str:
    import cv2
    import numpy as np

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return f"cvtColor shape={gray.shape}"


def _check_mediapipe() -> str:
    import mediapipe as mp

    # Tasks API is what we will use (Face Landmarker). Model files are
    # downloaded in Phase 4, so here we only confirm the API is importable.
    from mediapipe.tasks.python import vision

    has_landmarker = hasattr(vision, "FaceLandmarker")
    has_image = hasattr(mp, "Image")
    return f"tasks.vision.FaceLandmarker available={has_landmarker}, mp.Image={has_image}"


def _check_librosa() -> str:
    import librosa
    import numpy as np

    sr = 16000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    mfcc = librosa.feature.mfcc(y=tone, sr=sr, n_mfcc=13)
    f0 = librosa.yin(tone, fmin=80, fmax=400, sr=sr)
    return f"mfcc shape={mfcc.shape}, yin median f0={float(np.median(f0)):.1f} Hz (expected ~220)"


def _check_soundfile() -> str:
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(160, dtype=np.float32), 16000, format="WAV")
    buf.seek(0)
    data, sr = sf.read(buf)
    return f"wav roundtrip samples={len(data)}, sr={sr}"


def _check_yaml() -> str:
    import yaml

    return f"parsed={yaml.safe_load('a: 1')}"


CHECKS: list[tuple[str, str, Callable[[], str]]] = [
    ("numpy", "numpy", _check_numpy),
    ("scipy", "scipy", _check_scipy),
    ("pandas", "pandas", _check_pandas),
    ("scikit-learn", "sklearn", _check_sklearn),
    ("torch", "torch", _check_torch),
    ("torchvision", "torchvision", _check_torchvision),
    ("opencv (cv2)", "cv2", _check_cv2),
    ("mediapipe", "mediapipe", _check_mediapipe),
    ("librosa", "librosa", _check_librosa),
    ("soundfile", "soundfile", _check_soundfile),
    ("pyyaml", "yaml", _check_yaml),
]


def run_checks() -> list[CheckResult]:
    results = []
    for name, module_name, fn in CHECKS:
        try:
            version = _version(module_name)
            detail = fn()
            results.append(CheckResult(name, True, version, detail))
        except Exception as exc:  # report every failure, do not stop at the first
            results.append(CheckResult(name, False, "-", f"{type(exc).__name__}: {exc}"))
    return results


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    results = run_checks()
    width = max(len(r.name) for r in results)
    for r in results:
        status = "OK  " if r.ok else "FAIL"
        print(f"[{status}] {r.name.ljust(width)}  {r.version:<14} {r.detail}")
    failed = [r.name for r in results if not r.ok]
    print("All ML checks passed." if not failed else f"FAILED: {', '.join(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
