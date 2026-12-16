"""RAVDESS file-name label parsing.

The official naming convention (record 10.5281/zenodo.1188976) encodes seven
identifiers: MM-VC-EE-II-SS-RR-AA.wav. Labels come only from the file name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MODALITY = {"01": "full-AV", "02": "video-only", "03": "audio-only"}
VOCAL_CHANNEL = {"01": "speech", "02": "song"}
EMOTION = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
INTENSITY = {"01": "normal", "02": "strong"}
STATEMENT = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}
REPETITION = {"01": 1, "02": 2}

_PATTERN = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.wav$")


@dataclass(frozen=True)
class RavdessLabels:
    modality: str
    vocal_channel: str
    emotion: str
    intensity: str
    statement: str
    repetition: int
    actor: int

    @property
    def actor_sex(self) -> str:
        # Official: odd-numbered actors are male, even-numbered actors are female.
        return "male" if self.actor % 2 == 1 else "female"


def parse_filename(name: str | Path) -> RavdessLabels:
    """Parse a RAVDESS file name. Raises ValueError for anything off-convention."""
    base = Path(name).name
    match = _PATTERN.match(base)
    if not match:
        raise ValueError(f"Not a RAVDESS file name: {base!r}")
    mm, vc, ee, ii, ss, rr, aa = match.groups()
    tables = [
        (mm, MODALITY, "modality"),
        (vc, VOCAL_CHANNEL, "vocal channel"),
        (ee, EMOTION, "emotion"),
        (ii, INTENSITY, "intensity"),
        (ss, STATEMENT, "statement"),
        (rr, REPETITION, "repetition"),
    ]
    for code, table, label in tables:
        if code not in table:
            raise ValueError(f"Unknown {label} code {code!r} in {base!r}")
    actor = int(aa)
    if not 1 <= actor <= 24:
        raise ValueError(f"Actor id out of range in {base!r}")
    if ee == "01" and ii == "02":
        raise ValueError(f"Neutral has no strong intensity, but found in {base!r}")
    return RavdessLabels(
        modality=MODALITY[mm],
        vocal_channel=VOCAL_CHANNEL[vc],
        emotion=EMOTION[ee],
        intensity=INTENSITY[ii],
        statement=STATEMENT[ss],
        repetition=REPETITION[rr],
        actor=actor,
    )


def expected_speech_counts() -> dict[str, int]:
    """Per-emotion file counts implied by the official design for the speech audio set.

    24 actors x 2 statements x 2 repetitions x (2 intensities, or 1 for neutral).
    """
    per_intensity = 24 * 2 * 2
    return {emo: per_intensity * (1 if emo == "neutral" else 2) for emo in EMOTION.values()}
