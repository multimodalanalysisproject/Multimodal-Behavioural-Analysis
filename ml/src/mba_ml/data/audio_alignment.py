"""Multi-TPC audio alignment audit (check A4, MULTITPC_VERIFICATION_PROTOCOL.md section 5).

Two questions per session, answered from the WAV files and the speaking labels only:

1. Audio vs labels. The 60 Hz energy envelope of each slot's WAV file is correlated with that
   slot's speaking labels (`P{n} audio` != 0) at lags up to +-130 s. Lag L means audio frame t + L
   matches label frame t, so positive L means the audio events come later than the labels. The
   three slots are pooled (mean of their correlation profiles) for each segment: the whole
   session, the first and last thirds of the frames that labels and audio share, and sliding
   windows that would reveal internal gaps. Per-slot results are reported as well.
2. Slot files vs each other. GCC-PHAT on raw waveform chunks finds the time offset between each
   pair of slot files from crosstalk (the same sound reaching every microphone). Acoustic path
   differences are a few milliseconds, so larger offsets are offsets between the files. A robust
   line through the chunk offsets gives the start offset and the clock drift of each pair.

A peak counts as a clear match only against lags more than 10 s away: nearer lags share the
peak's shoulder, because speech envelopes are correlated over several seconds.

The envelopes and chunks are computed in memory for this check only. They are not saved and are
not model features. WAV headers are parsed directly (RIFF chunks) and cross-checked with
soundfile; no sample rate is assumed. Files are only read.

Labels come from captions, so an audio-label lag measures caption timing error plus any
synchronization error, and the two cannot be separated. "Verified" means that the audio and the
labels share a start and do not drift, and that the slot files agree, within the limits below.
It is not proof of frame accuracy, and it says nothing about gaze or mocap.

Run from the repository root (writes data/metadata/verification/multi_tpc_audio_alignment.json):
    uv run python -m mba_ml.data.audio_alignment
"""

from __future__ import annotations

import json
import struct
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
from scipy.stats import theilslopes

FPS = 60
DATA_SUBDIR = "raw/multi_tpc/extracted/Data"
SLOTS = ("PC_1", "PC_2", "PC_3")
PAIRS = ((0, 1), (0, 2), (1, 2))

# Audio vs labels (seconds unless stated).
SEARCH_S = 130.0  # covers the largest length mismatch outside 02-11-2022 S2 (123.5 s)
WINDOW_S = 120.0
WINDOW_STEP_S = 60.0
MIN_OVERLAP = 0.8  # share of the shorter series that a scored lag must overlap
MIN_SPEECH_S = 10.0  # a slot joins a segment's pooled profile only with this much speech in it
BACKGROUND_EXCLUSION_S = 10.0

# Slot files vs each other.
CHUNK_S = 10.0
CHUNK_STEP_S = 30.0  # at most; shorter sessions are sampled more densely
MIN_CHUNKS = 24
MAX_SLOT_OFFSET_S = 1.0  # GCC search range
MAX_CLOSURE_MS = 2.0  # |L01 + L12 - L02|: the three pair offsets must agree
MIN_GCC_QUALITY = 10.0  # peak / median |GCC|
FIT_OUTLIER_MS = 20.0  # chunks further than this from the fitted line are outliers
MIN_SYNC_CHUNKS = 4

# Decision limits. Lag-change limits are A4's (protocol section 5). The others are this audit's
# own and provisional (GAZE_QUALITY_REPORT.md section 9).
LAG_CHANGE_WARN_S = 0.25
LAG_CHANGE_EXCLUDE_S = 0.5
MAX_START_OFFSET_S = 0.5  # |audio-label lag| above this: the audio does not start with the labels
CLEAR_MIN_R = 0.10
CLEAR_MIN_MARGIN = 0.05  # peak minus the best background value
MIN_CLEAR_WINDOW_SHARE = 0.8  # windows with a clear match, over the whole session
MIN_SLOT_R_AT_LAG = 0.10  # every slot with enough speech must match its labels at the pooled lag
MAX_SLOT_SYNC_S = 0.1  # largest allowed offset between slot files anywhere in the session


# ----------------------------------------------------------------------------------------------
# WAV headers


def read_wav_header(path: Path) -> dict:
    """Parse the RIFF/WAVE chunks without decoding audio. Raises ValueError on a malformed file."""
    size = path.stat().st_size
    fmt, data_offset, data_bytes = None, None, None
    with path.open("rb") as f:
        riff, _, wave = struct.unpack("<4sI4s", f.read(12))
        if riff != b"RIFF" or wave != b"WAVE":
            raise ValueError(f"{path.name}: not a RIFF/WAVE file")
        while len(head := f.read(8)) == 8:
            chunk_id, chunk_size = struct.unpack("<4sI", head)
            if chunk_id == b"fmt ":
                tag, channels, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", f.read(16))
                fmt = {
                    "format_tag": tag,
                    "channels": channels,
                    "sample_rate": rate,
                    "byte_rate": byte_rate,
                    "block_align": align,
                    "bits_per_sample": bits,
                }
                f.seek(chunk_size - 16 + chunk_size % 2, 1)
                continue
            if chunk_id == b"data":
                data_offset, data_bytes = f.tell(), chunk_size
            f.seek(chunk_size + chunk_size % 2, 1)
    if fmt is None or data_bytes is None:
        raise ValueError(f"{path.name}: missing fmt or data chunk")
    if fmt["block_align"] != fmt["channels"] * fmt["bits_per_sample"] // 8:
        raise ValueError(f"{path.name}: inconsistent block alignment")
    frames = data_bytes // fmt["block_align"]
    return fmt | {
        "data_bytes": data_bytes,
        "file_bytes": size,
        "data_complete": data_offset + data_bytes <= size,
        "frames": frames,
        "duration_s": frames / fmt["sample_rate"],
        "frames60": frames * FPS // fmt["sample_rate"],
    }


def header_matches_soundfile(path: Path, header: dict) -> bool:
    import soundfile as sf

    info = sf.info(str(path))
    expected = (header["sample_rate"], header["channels"], header["frames"])
    return (info.samplerate, info.channels, info.frames) == expected


# ----------------------------------------------------------------------------------------------
# Audio vs labels


def frame_energy_from_samples(samples: np.ndarray, sample_rate: int, start: int = 0) -> tuple:
    """(first frame, sum of squares, sample count) per 60 Hz frame; channels are averaged.

    Sample i belongs to frame floor(i * 60 / sample_rate); `start` is the index of samples[0].
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    idx = (np.arange(start, start + len(samples)) * FPS) // sample_rate
    first = int(idx[0]) if len(idx) else 0
    return (
        first,
        np.bincount(idx - first, weights=(samples**2).mean(axis=1)),
        np.bincount(idx - first),
    )


def log_energy(path: Path, sample_rate: int, n_samples: int) -> np.ndarray:
    """log10 mean-square energy per 60 Hz frame, read in blocks."""
    import soundfile as sf

    n_frames = -(-n_samples * FPS // sample_rate)
    total, count = np.zeros(n_frames), np.zeros(n_frames)
    start = 0
    for block in sf.blocks(str(path), blocksize=sample_rate * 20, dtype="float32", always_2d=True):
        first, sq, cnt = frame_energy_from_samples(block, sample_rate, start)
        total[first : first + len(sq)] += sq
        count[first : first + len(cnt)] += cnt
        start += len(block)
    return np.log10(total / np.maximum(count, 1) + 1e-10)


def lag_profile(
    x: np.ndarray, y: np.ndarray, offset: int, max_lag: int, min_overlap: int | None = None
) -> tuple:
    """Pearson r between x[t + offset + L] and y[t] for L in [-max_lag, max_lag].

    Only pairs inside both arrays are used. A lag is NaN if fewer than `min_overlap` pairs
    (default MIN_OVERLAP * len(y)) overlap or either side is constant. Returns (lags, r).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if min_overlap is None:
        min_overlap = round(MIN_OVERLAP * len(y))
    full = correlate(x, y, mode="full", method="fft")
    k = correlation_lags(len(x), len(y), mode="full")  # pairs x[t + k] with y[t]
    lags = np.arange(-max_lag, max_lag + 1)
    want = lags + offset
    valid = (want >= k[0]) & (want <= k[-1])
    r = np.full(len(lags), np.nan)
    kk = want[valid]

    cx, cx2 = np.concatenate(([0], np.cumsum(x))), np.concatenate(([0], np.cumsum(x * x)))
    cy, cy2 = np.concatenate(([0], np.cumsum(y))), np.concatenate(([0], np.cumsum(y * y)))
    t0 = np.maximum(0, -kk)
    t1 = np.maximum(np.minimum(len(y), len(x) - kk), t0)
    n = t1 - t0
    sx, sx2 = cx[t1 + kk] - cx[t0 + kk], cx2[t1 + kk] - cx2[t0 + kk]
    sy, sy2 = cy[t1] - cy[t0], cy2[t1] - cy2[t0]
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = full[kk - k[0]] - sx * sy / n
        var = (sx2 - sx**2 / n) * (sy2 - sy**2 / n)
        values = cov / np.sqrt(var)
    ok = (n >= max(min_overlap, 2)) & (var > 1e-12)
    r[np.flatnonzero(valid)[ok]] = values[ok]
    return lags, r


def best_lag(lags: np.ndarray, r: np.ndarray) -> dict:
    """Peak of a lag profile and whether it is a clear match against far-away lags."""
    none = {"lag_s": None, "r": None, "margin": None, "clear": False}
    if r is None or not np.isfinite(r).any():
        return none
    i = int(np.nanargmax(r))
    peak = float(r[i])
    far = (np.abs(lags - lags[i]) > BACKGROUND_EXCLUSION_S * FPS) & np.isfinite(r)
    result = {"lag_s": round(int(lags[i]) / FPS, 3), "r": round(peak, 3)}
    if far.sum() < BACKGROUND_EXCLUSION_S * FPS:  # too little background to judge the peak
        return result | {"margin": None, "clear": False}
    margin = peak - float(r[far].max())
    clear = peak >= CLEAR_MIN_R and margin >= CLEAR_MIN_MARGIN
    return result | {"margin": round(margin, 3), "clear": bool(clear)}


def _nanmean(profiles: list) -> np.ndarray:
    """Mean over slots, ignoring NaN; all-NaN lags stay NaN without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(profiles, axis=0)


def pooled_segment(energies: list, speaking: list, lo: int, hi: int, search: int) -> dict:
    """Mean correlation profile of the slots with enough speech in [lo, hi), and its peak."""
    profiles, used = [], []
    for slot, (e, s) in enumerate(zip(energies, speaking, strict=True)):
        if s[lo:hi].sum() >= MIN_SPEECH_S * FPS:
            profiles.append(lag_profile(e, s[lo:hi], lo, search)[1])
            used.append(SLOTS[slot])
    if not profiles:
        return best_lag(np.arange(1), None) | {"slots": [], "slot_r_at_lag": {}}
    peak = best_lag(np.arange(-search, search + 1), _nanmean(profiles))
    at = {}
    if peak["lag_s"] is not None:
        i = round(peak["lag_s"] * FPS) + search
        at = {slot: _round(p[i]) for slot, p in zip(used, profiles, strict=True)}
    return peak | {"slots": used, "slot_r_at_lag": at}


def _round(value: float) -> float | None:
    return round(float(value), 3) if np.isfinite(value) else None


def audio_label_lags(energies: list, speaking: list) -> dict:
    """Pooled and per-slot audio-label lags of one session."""
    search = round(SEARCH_S * FPS)
    common = min(min(map(len, energies)), min(map(len, speaking)))

    # Whole session, every overlap allowed (also tests end-aligned audio when it is shorter).
    whole = []
    for e, s in zip(energies, speaking, strict=True):
        shorter = min(len(e), len(s))
        whole.append(lag_profile(e, s, 0, search, round(MIN_OVERLAP * shorter))[1])
    lags = np.arange(-search, search + 1)
    wide = best_lag(lags, _nanmean(whole))

    third = common // 3
    first = pooled_segment(energies, speaking, 0, third, search)
    last = pooled_segment(energies, speaking, common - third, common, search)
    size, step = round(WINDOW_S * FPS), round(WINDOW_STEP_S * FPS)
    windows = [
        {"start_s": round(lo / FPS, 1)} | pooled_segment(energies, speaking, lo, lo + size, search)
        for lo in range(0, max(common - size, 0) + 1, step)
    ]
    per_slot = {
        SLOTS[i]: {
            "whole": best_lag(lags, whole[i]),
            "first_third": pooled_segment([e], [s], 0, third, search),
            "last_third": pooled_segment([e], [s], common - third, common, search),
        }
        for i, (e, s) in enumerate(zip(energies, speaking, strict=True))
    }
    for slot in per_slot.values():
        for part in ("first_third", "last_third"):
            slot[part].pop("slots", None)
            slot[part].pop("slot_r_at_lag", None)
    return {
        "common_frames": int(common),
        "whole": wide,
        "first_third": first,
        "last_third": last,
        "windows": windows,
        "per_slot": per_slot,
    }


def audio_label_verdict(lags: dict) -> dict:
    """A4 decision on the pooled lags."""
    first, last, wide = lags["first_third"], lags["last_third"], lags["whole"]
    clear = [w["lag_s"] for w in lags["windows"] if w["clear"]]
    spread = round(max(clear) - min(clear), 3) if clear else None
    out = {
        "window_lag_spread_s": spread,
        "clear_windows": f"{len(clear)} of {len(lags['windows'])}",
    }
    if not (first["clear"] and last["clear"]):
        return out | {"status": "unverified", "lag_change_s": None, "reasons": ["no clear match"]}
    # Two clear thirds that disagree are evidence of misalignment even when the whole-session
    # profile has no single clear peak, so the whole session is checked only afterwards.
    change = round(abs(last["lag_s"] - first["lag_s"]), 3)
    reasons = []
    for name, part in (("first", first), ("last", last)):
        for slot, r in part["slot_r_at_lag"].items():
            if r is None or r < MIN_SLOT_R_AT_LAG:
                reasons.append(f"{slot} does not match its labels at the pooled lag ({name} third)")
    windows = lags["windows"]
    if windows and len(clear) < MIN_CLEAR_WINDOW_SHARE * len(windows):
        reasons.append(f"clear match in only {len(clear)} of {len(windows)} windows")
    if change > LAG_CHANGE_EXCLUDE_S:
        reasons.append(f"lag changes by {change:.2f} s between the thirds")
    if spread is not None and spread > LAG_CHANGE_EXCLUDE_S:
        reasons.append(f"window lags spread over {spread:.2f} s (possible gap or jump)")
    if reasons:
        status = "exclude"
    elif abs(first["lag_s"]) > MAX_START_OFFSET_S:
        status, reasons = "offset", [f"audio starts {first['lag_s']:+.2f} s from the labels"]
    elif not wide["clear"]:
        status, reasons = "unverified", ["no clear match over the whole session"]
    elif abs(wide["lag_s"]) > MAX_START_OFFSET_S:
        status, reasons = "offset", [f"whole-session lag {wide['lag_s']:+.2f} s"]
    elif change > LAG_CHANGE_WARN_S or (spread is not None and spread > LAG_CHANGE_WARN_S):
        status, reasons = "warning", ["lag change between 0.25 and 0.5 s"]
    else:
        status = "verified"
    return out | {"status": status, "lag_change_s": change, "reasons": reasons}


# ----------------------------------------------------------------------------------------------
# Slot files vs each other


def gcc_phat(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """(lag, quality): a[t + lag] best matches b[t]; quality = peak / median |GCC|."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    spectrum = np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n))
    cc = np.fft.irfft(spectrum / (np.abs(spectrum) + 1e-12), n)
    cc = np.concatenate((cc[-max_lag:], cc[: max_lag + 1]))
    i = int(np.argmax(cc))
    return i - max_lag, float(cc[i] / (np.median(np.abs(cc)) + 1e-12))


def fit_offsets(times_s: np.ndarray, offsets_ms: np.ndarray, duration_s: float) -> dict:
    """Robust line (Theil-Sen) through chunk offsets: start offset, drift, extremes, outliers."""
    if len(times_s) < 2:
        return {"chunks": int(len(times_s))}
    slope, intercept, _, _ = theilslopes(offsets_ms, times_s)
    residual = offsets_ms - (intercept + slope * times_s)
    inlier = np.abs(residual) <= FIT_OUTLIER_MS
    if inlier.sum() >= 2:
        slope, intercept, _, _ = theilslopes(offsets_ms[inlier], times_s[inlier])
    ends = intercept + slope * np.array([0.0, duration_s])
    return {
        "chunks": int(len(times_s)),
        "outlier_chunks": int((~inlier).sum()),
        "start_ms": round(float(ends[0]), 1),
        "end_ms": round(float(ends[1]), 1),
        "drift_ppm": round(float(slope) * 1000, 1),
        "max_abs_ms": round(float(np.abs(ends).max()), 1),
    }


def _read_mono(path: Path, start: int, frames: int) -> np.ndarray:
    import soundfile as sf

    samples, _ = sf.read(str(path), start=start, frames=frames, dtype="float64", always_2d=True)
    return samples.mean(axis=1)


def slot_sync(paths: list[Path], sample_rate: int, n_samples: int) -> dict:
    """Offsets between the slot files over the session, from crosstalk."""

    size = round(CHUNK_S * sample_rate)
    span = n_samples - size
    if span < 0:
        return {"chunks_total": 0, "chunks_accepted": 0, "pairs": {}}
    count = max(MIN_CHUNKS, span // round(CHUNK_STEP_S * sample_rate) + 1)
    starts = np.unique(np.linspace(0, span, count).astype(int))
    max_lag = round(MAX_SLOT_OFFSET_S * sample_rate)
    times, offsets, total = [], [], 0
    for start in starts:
        total += 1
        x = [_read_mono(p, int(start), size) for p in paths]
        res = [gcc_phat(x[i], x[j], max_lag) for i, j in PAIRS]
        (l01, q01), (l02, q02), (l12, q12) = res
        closure_ms = abs(l01 + l12 - l02) / sample_rate * 1000
        if closure_ms <= MAX_CLOSURE_MS and min(q01, q02, q12) >= MIN_GCC_QUALITY:
            times.append(start / sample_rate)
            offsets.append([l01, l02, l12])
    times_a = np.array(times)
    offs = np.array(offsets, dtype=float).reshape(-1, 3) / sample_rate * 1000
    duration = n_samples / sample_rate
    pairs = {
        f"{SLOTS[i]}-{SLOTS[j]}": fit_offsets(times_a, offs[:, k], duration)
        for k, (i, j) in enumerate(PAIRS)
    }
    return {"chunks_total": total, "chunks_accepted": len(times), "pairs": pairs}


def slot_sync_verdict(sync: dict) -> dict:
    if sync["chunks_accepted"] < MIN_SYNC_CHUNKS:
        return {"status": "unverified", "reasons": ["too few chunks with a consistent offset"]}
    worst = max(p["max_abs_ms"] for p in sync["pairs"].values())
    if worst > MAX_SLOT_SYNC_S * 1000:
        return {
            "status": "offset",
            "max_abs_ms": worst,
            "reasons": [f"slot files differ by up to {worst:.0f} ms"],
        }
    return {"status": "synchronous", "max_abs_ms": worst, "reasons": []}


# ----------------------------------------------------------------------------------------------
# Sessions and report


def alignment_status(audio_label: str, sync: str) -> str:
    """verified only if both parts are; otherwise the more serious problem."""
    if audio_label == "verified" and sync == "synchronous":
        return "verified"
    if audio_label in ("exclude", "offset"):
        return audio_label
    if sync == "offset":
        return "slot_offset"
    return "warning" if audio_label == "warning" and sync == "synchronous" else "unverified"


def trim_boundaries(stream_frames: dict, headers: dict) -> dict:
    """Exact common range, assuming every stream starts at frame 0. Use for verified sessions only.

    stream_frames: stream name -> length in 60 Hz frames (annotation, gaze_PC_n, mocap_PC_n).
    """
    audio = {f"audio_{slot}": h["frames60"] for slot, h in headers.items()}
    lengths = stream_frames | audio
    end = int(min(lengths.values()))
    return {
        "first_frame": 0,
        "end_frame_exclusive": end,
        "end_s": round(end / FPS, 3),
        "limited_by": sorted(k for k, v in lengths.items() if v == end),
        "frames_removed": {k: int(v - end) for k, v in lengths.items() if v > end},
        "audio_samples": {
            slot: {"first": 0, "end_exclusive": end * h["sample_rate"] // FPS}
            for slot, h in headers.items()
        },
    }


def audit_session(data_root: Path, date: str, session: int, lengths: dict) -> dict:
    annotation = pd.read_csv(
        data_root / f"AudioGazeGBack/{date}_Session_{session}_audio_gaze_gback.csv",
        usecols=[f"P{pc} audio" for pc in (1, 2, 3)],
    )
    paths = [data_root / f"Audio/{date}/Session_{session}_{slot}_audio.wav" for slot in SLOTS]
    headers = {}
    for slot, path in zip(SLOTS, paths, strict=True):
        headers[slot] = read_wav_header(path)
        headers[slot]["matches_soundfile"] = header_matches_soundfile(path, headers[slot])
    energies = [
        log_energy(p, h["sample_rate"], h["frames"])
        for p, h in zip(paths, headers.values(), strict=True)
    ]
    speaking = [(annotation[f"P{pc} audio"].to_numpy() != 0).astype(float) for pc in (1, 2, 3)]

    lags = audio_label_lags(energies, speaking)
    lag_verdict = audio_label_verdict(lags)
    rates = {h["sample_rate"] for h in headers.values()}
    if len(rates) == 1:
        sync = slot_sync(paths, rates.pop(), min(h["frames"] for h in headers.values()))
        sync_verdict = slot_sync_verdict(sync)
    else:
        sync, sync_verdict = None, {"status": "unverified", "reasons": ["sample rates differ"]}
    status = alignment_status(lag_verdict["status"], sync_verdict["status"])
    streams = {k: v for k, v in lengths.items() if not k.startswith("audio")}
    return {
        "wav_headers": headers,
        "audio_label": lags | {"verdict": lag_verdict},
        "slot_sync": (sync or {}) | {"verdict": sync_verdict},
        "alignment_status": status,
        "trim_boundaries": trim_boundaries(streams, headers) if status == "verified" else None,
    }


def settings() -> dict:
    return {
        "fps": FPS,
        "lag_sign": "audio frame = label frame + lag; positive = audio later than labels",
        "speaking": "P{n} audio != 0",
        "search_s": SEARCH_S,
        "window_s": WINDOW_S,
        "window_step_s": WINDOW_STEP_S,
        "min_overlap": MIN_OVERLAP,
        "min_speech_s": MIN_SPEECH_S,
        "background_exclusion_s": BACKGROUND_EXCLUSION_S,
        "clear_min_r": CLEAR_MIN_R,
        "clear_min_margin": CLEAR_MIN_MARGIN,
        "min_clear_window_share": MIN_CLEAR_WINDOW_SHARE,
        "min_slot_r_at_lag": MIN_SLOT_R_AT_LAG,
        "lag_change_warn_s": LAG_CHANGE_WARN_S,
        "lag_change_exclude_s": LAG_CHANGE_EXCLUDE_S,
        "max_start_offset_s": MAX_START_OFFSET_S,
        "slot_sync": {
            "chunk_s": CHUNK_S,
            "chunk_step_s": CHUNK_STEP_S,
            "min_chunks": MIN_CHUNKS,
            "max_offset_searched_s": MAX_SLOT_OFFSET_S,
            "max_closure_ms": MAX_CLOSURE_MS,
            "min_gcc_quality": MIN_GCC_QUALITY,
            "fit_outlier_ms": FIT_OUTLIER_MS,
            "min_accepted_chunks": MIN_SYNC_CHUNKS,
            "max_slot_offset_s": MAX_SLOT_SYNC_S,
        },
        "status": "provisional, not frozen",
    }


def build_report(data_root: Path, sessions: dict) -> dict:
    """`sessions`: session key (e.g. 03-04-2022_S1) -> length_frames from multi_tpc.json."""
    results = {}
    for key, lengths in sessions.items():
        date, session = key.split("_S")
        results[key] = audit_session(data_root, date, int(session), lengths)
    return {
        "dataset": "multi_tpc",
        "check": "A4 audio alignment",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": settings(),
        "sessions": results,
    }


def main() -> None:
    from mba_ml.data.verify import METADATA_DIR, data_dir

    verification = METADATA_DIR / "verification"
    sessions = json.loads((verification / "multi_tpc.json").read_text(encoding="utf-8"))
    lengths = {key: s["length_frames"] for key, s in sessions["sessions"].items()}
    report = build_report(data_dir() / DATA_SUBDIR, lengths)
    out = verification / "multi_tpc_audio_alignment.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, s in report["sessions"].items():
        lag = s["audio_label"]
        print(
            f"{key:15} {s['alignment_status']:12} audio-label {lag['verdict']['status']:10} "
            f"{lag['first_third']['lag_s']}/{lag['last_third']['lag_s']} s  "
            f"slots {s['slot_sync']['verdict']['status']}"
        )


if __name__ == "__main__":
    main()
