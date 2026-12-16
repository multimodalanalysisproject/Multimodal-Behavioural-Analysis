"""Multi-TPC file layout, annotation encoding and label-derivation helpers.

Sources (checked 2026-12-16):
- File tree: Zenodo record 10.5281/zenodo.17935560, archive preview (322 files).
- Annotation encoding: authors' repository, Processing/Annotation/README.md.
- Frame rate: record description ("common temporal resolution of 60 Hz").

Column NAMES in the released CSVs are not documented; the README lists them as
"P1 audio | P2 audio | P3 audio | P1 Gaze | ... | P3_nodding" and the authors' code
writes lower-case "p1_headshaking"/"p1_nodding". The verification tool reports the
real headers; nothing here assumes them beyond pattern matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

FRAME_RATE_HZ = 60

# Sessions present in the released archive, by recording date (from the Zenodo preview).
SESSIONS: dict[str, tuple[int, ...]] = {
    "12-15-2021": (1, 2, 3, 4),
    "01-28-2022": (1, 2, 3, 4, 5, 6),
    "02-11-2022": (2, 3),
    "03-04-2022": (1, 2, 3),
    "03-05-2022": (1, 2),
    "03-11-2022": (1, 2, 3),
    "03-12-2022": (1, 2, 3),
}
PARTICIPANT_SLOTS = (1, 2, 3)  # PC_1..PC_3 = seat/computer slot, NOT a person identifier

# Documented encodings (Processing/Annotation/README.md).
SPEAKING_STATE = {0: "silent", 1: "speaking", 2: "verbal_backchannel"}
GAZE_TARGET = {0: "neither_listener", 1: "left_participant", 2: "right_participant"}
GESTURE = {0: "absent", 1: "present"}
VERBAL_BACKCHANNEL_WORDS = ("yeah", "oh", "um", "okay", "cool", "right", "uh")

_PER_PARTICIPANT = re.compile(
    r"^Session_(?P<session>\d+)_PC_(?P<pc>[123])_"
    r"(?P<kind>audio\.wav|EyeTracker_data_gapfilled\.txt|EyeTracker_data\.txt|"
    r"mocap_data\.txt|words\.csv)$"
)
_PER_SESSION = re.compile(
    r"^(?P<date>\d{2}-\d{2}-\d{4})_Session_(?P<session>\d+)_"
    r"(?P<kind>prosody\.csv|audio_gaze_gback\.csv)$"
)


@dataclass(frozen=True)
class SessionId:
    date: str
    session: int

    @property
    def key(self) -> str:
        return f"{self.date}_S{self.session}"


def all_sessions() -> list[SessionId]:
    return [SessionId(d, s) for d, sessions in SESSIONS.items() for s in sessions]


def parse_per_participant(filename: str) -> dict | None:
    m = _PER_PARTICIPANT.match(filename)
    if not m:
        return None
    return {"session": int(m["session"]), "pc": int(m["pc"]), "kind": m["kind"]}


def parse_per_session(filename: str) -> dict | None:
    m = _PER_SESSION.match(filename)
    if not m:
        return None
    return {"date": m["date"], "session": int(m["session"]), "kind": m["kind"]}


def expected_files() -> set[str]:
    """Every file path (relative to the archive root) listed in the official preview."""
    files: set[str] = set()
    for sid in all_sessions():
        d, s = sid.date, sid.session
        files.add(f"Data/Prosody/{d}_Session_{s}_prosody.csv")
        files.add(f"Data/AudioGazeGBack/{d}_Session_{s}_audio_gaze_gback.csv")
        for pc in PARTICIPANT_SLOTS:
            stem = f"Session_{s}_PC_{pc}"
            files.add(f"Data/Audio/{d}/{stem}_audio.wav")
            files.add(f"Data/Mocap/{d}/{stem}_mocap_data.txt")
            files.add(f"Data/Word/{d}/{stem}_words.csv")
            gaze = "EyeTracker_data.txt" if d == "12-15-2021" else "EyeTracker_data_gapfilled.txt"
            files.add(f"Data/Gaze/{d}/{stem}_{gaze}")
    return files


def runs(binary: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) index pairs of consecutive True/1 runs."""
    x = np.asarray(binary).astype(bool).astype(np.int8)
    edges = np.diff(np.concatenate(([0], x, [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def merge_short_gaps(binary: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill silent gaps of at most max_gap_frames between two active runs."""
    x = np.asarray(binary).astype(bool).copy()
    r = runs(x)
    for (_, prev_end), (next_start, _) in zip(r, r[1:], strict=False):
        if next_start - prev_end <= max_gap_frames:
            x[prev_end:next_start] = True
    return x


@dataclass(frozen=True)
class TurnOnsetConfig:
    """Provisional target from RESEARCH_TASK_DEFINITION.md (Task C)."""

    fps: int = FRAME_RATE_HZ
    context_s: float = 4.0
    horizon_s: float = 1.0
    min_turn_s: float = 0.5
    min_silence_before_s: float = 0.5
    merge_gap_s: float = 0.2
    stride_s: float = 0.5
    ignore_first_s: float = 10.0  # authors discard caption sentences starting before 10 s


def turn_onsets(speaking_state: np.ndarray, cfg: TurnOnsetConfig) -> list[int]:
    """Frame indices where a turn starts.

    A turn is a run of state == 1 (speaking; verbal backchannels, state 2, are NOT
    turns) after merging gaps <= merge_gap_s, lasting at least min_turn_s.
    """
    speaking = np.asarray(speaking_state) == 1
    merged = merge_short_gaps(speaking, round(cfg.merge_gap_s * cfg.fps))
    min_len = round(cfg.min_turn_s * cfg.fps)
    return [s for s, e in runs(merged) if e - s >= min_len]


def turn_onset_windows(speaking_state: np.ndarray, cfg: TurnOnsetConfig) -> tuple[np.ndarray, ...]:
    """Prediction points t0 and labels for one participant.

    Returns (t0_frames, labels). A point is eligible when the full context fits, the
    horizon fits, t0 is after ignore_first_s, and the participant is not speaking or
    backchanneling during the last min_silence_before_s. Label = 1 if a turn onset lies
    in (t0, t0 + horizon]. Only past frames are used for eligibility (strictly causal).
    """
    state = np.asarray(speaking_state)
    n = len(state)
    fps = cfg.fps
    ctx, hor = round(cfg.context_s * fps), round(cfg.horizon_s * fps)
    quiet, stride = round(cfg.min_silence_before_s * fps), round(cfg.stride_s * fps)
    start = max(ctx, round(cfg.ignore_first_s * fps), quiet)
    onsets = np.array(turn_onsets(state, cfg), dtype=int)
    t0s, labels = [], []
    for t0 in range(start, n - hor, stride):
        if np.any(state[t0 - quiet + 1 : t0 + 1] != 0):
            continue
        t0s.append(t0)
        labels.append(int(np.any((onsets > t0) & (onsets <= t0 + hor))))
    return np.array(t0s, dtype=int), np.array(labels, dtype=int)
