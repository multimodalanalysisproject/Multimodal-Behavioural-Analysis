"""MPIIFaceGaze crop dataset for the gaze CNN (PREPROCESSING_STRATEGY.md §1.4-1.7).

Reads the per-participant files written by `mpiifacegaze_crops.write_participant_crops`:
    <crops_dir>/<pXX>.npz: crops (N, S, S, 3) uint8 RGB, gaze_pitch_yaw_deg (N, 2), head_rvec_norm,
    coverage, image_path, integrity_flags
The writer stores the archive uncompressed, so the crops are memory-mapped instead of loaded.

- Exclusions (V3, V5, V6) are applied again here by (participant, image_path), so a file written
  with an older exclusion list can never leak an excluded image into training or evaluation.
- Flagged rows (V4, V6b) are kept; `flagged` marks them for separate reporting (T4).
- Pixels: ImageNet mean/std (§1.5), as in `mpiifacegaze_prep.imagenet_normalize`.
- Augmentation (§1.7, training only): brightness, contrast and saturation jitter and a small
  Gaussian blur. No horizontal flip: a flip would also need the yaw sign flipped. Each sample's
  augmentation is fixed by (seed, epoch, index), so runs are reproducible.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import gaussian_blur

from mba_ml.features.eye.mpiifacegaze_prep import IMAGENET_MEAN, IMAGENET_STD

REQUIRED_KEYS = ("crops", "gaze_pitch_yaw_deg", "image_path", "integrity_flags")


@dataclass(frozen=True)
class AugmentConfig:
    """Training-time augmentation. Factors are drawn uniformly from [1 - x, 1 + x]."""

    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    blur_probability: float = 0.3
    blur_sigma: tuple[float, float] = (0.1, 1.0)

    def __post_init__(self) -> None:
        if not all(0 <= x < 1 for x in (self.brightness, self.contrast, self.saturation)):
            raise ValueError("jitter strengths must be in [0, 1)")
        if not 0 <= self.blur_probability <= 1:
            raise ValueError("blur_probability must be in [0, 1]")
        lo, hi = self.blur_sigma
        if not 0 < lo <= hi:
            raise ValueError("blur_sigma must be 0 < low <= high")


def _memmap_stored_npy(path: Path, member: str) -> np.ndarray:
    """Memory-map one uncompressed .npy member of a zip archive (read-only)."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            return np.load(z.open(member), allow_pickle=False)
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: bad local header for {member}")
        start = info.header_offset + 30 + int.from_bytes(header[26:28], "little")
        start += int.from_bytes(header[28:30], "little")
        f.seek(start)
        version = np.lib.format.read_magic(f)
        read_header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }.get(version)
        if read_header is None:
            raise ValueError(f"{path}: unsupported .npy format version {version}")
        shape, fortran, dtype = read_header(f)
        offset = f.tell()
    return np.memmap(
        path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C"
    )


def load_participant(path: Path) -> dict:
    """Arrays of one participant file; `crops` is memory-mapped when stored uncompressed."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        small = {k: z[k] for k in z.files if k != "crops"}
    arrays = {"crops": _memmap_stored_npy(path, "crops.npy"), **small}
    n = len(arrays["crops"])
    if (
        arrays["crops"].dtype != np.uint8
        or arrays["crops"].ndim != 4
        or arrays["crops"].shape[3] != 3
    ):
        raise ValueError(f"{path}: crops must be (N, S, S, 3) uint8")
    if arrays["gaze_pitch_yaw_deg"].shape != (n, 2) or len(arrays["image_path"]) != n:
        raise ValueError(f"{path}: array lengths differ")
    return arrays


class GazeCropDataset(Dataset):
    """Face crops and (pitch, yaw) targets of the given participants, exclusions removed.

    Items: (image (3, S, S) float32 ImageNet-normalised, target (2,) float32 degrees, index).
    """

    def __init__(
        self,
        crops_dir: Path,
        participants: list[str],
        exclusions: set[tuple[str, str]],
        augment: AugmentConfig | None = None,
        seed: int = 0,
    ) -> None:
        if len(set(participants)) != len(participants) or not participants:
            raise ValueError("participants must be distinct and non-empty")
        self.participants = list(participants)
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self._crops: list[np.ndarray] = []
        rows, targets, ids, flagged = [], [], [], []
        for k, pid in enumerate(self.participants):
            arrays = load_participant(Path(crops_dir) / f"{pid}.npz")
            keep = np.array([(pid, str(p)) not in exclusions for p in arrays["image_path"]], bool)
            idx = np.flatnonzero(keep)
            self._crops.append(arrays["crops"])
            rows.append(np.column_stack((np.full(len(idx), k), idx)))
            targets.append(arrays["gaze_pitch_yaw_deg"][idx].astype(np.float32))
            ids += [(pid, str(p)) for p in arrays["image_path"][idx]]
            flagged.append(np.char.str_len(arrays["integrity_flags"][idx].astype(str)) > 0)
        self._rows = np.concatenate(rows).astype(np.int64)
        self.targets = np.concatenate(targets)
        self.ids = ids
        self.flagged = np.concatenate(flagged)
        self.excluded_dropped = sum(len(c) for c in self._crops) - len(self._rows)
        if not np.isfinite(self.targets).all():
            raise ValueError("non-finite gaze targets")

    def __len__(self) -> int:
        return len(self._rows)

    def set_epoch(self, epoch: int) -> None:
        """Changes the augmentation draw; has no effect without augmentation."""
        self.epoch = int(epoch)

    def image(self, i: int) -> np.ndarray:
        k, j = self._rows[i]
        return np.asarray(self._crops[k][j])

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.image(i).astype(np.float32) / 255.0).permute(2, 0, 1)
        if self.augment is not None:
            state = np.random.SeedSequence([self.seed, self.epoch, int(i)]).generate_state(1)[0]
            x = _augment(x, self.augment, torch.Generator().manual_seed(int(state)))
        mean = torch.from_numpy(IMAGENET_MEAN)[:, None, None]
        std = torch.from_numpy(IMAGENET_STD)[:, None, None]
        return (x - mean) / std, torch.from_numpy(self.targets[i]), i


def _augment(x: torch.Tensor, cfg: AugmentConfig, g: torch.Generator) -> torch.Tensor:
    """Colour jitter and optional blur of a (3, H, W) image in [0, 1]; never moves pixels."""

    def factor(strength: float) -> float:
        return 1.0 + strength * (2 * torch.rand((), generator=g).item() - 1)

    x = x * factor(cfg.brightness)
    mean = x.mean()
    x = (x - mean) * factor(cfg.contrast) + mean
    gray = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None]
    x = (x - gray) * factor(cfg.saturation) + gray
    if torch.rand((), generator=g).item() < cfg.blur_probability:
        lo, hi = cfg.blur_sigma
        sigma = lo + (hi - lo) * torch.rand((), generator=g).item()
        x = gaussian_blur(x, kernel_size=[3, 3], sigma=[sigma, sigma])
    return x.clamp(0.0, 1.0)
