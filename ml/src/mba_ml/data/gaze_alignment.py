"""Multi-TPC gaze-to-audio alignment check (A5). Criteria pre-registered 2026-12-21.

No file in the release carries timestamps: gaze, mocap, annotations and prosody are row sequences
at a documented 60 Hz, and nothing records gaze and audio together. Gaze-to-audio alignment can
therefore only be tested indirectly, per recording (session x slot), with two independent parts:

A5a  Gaze vs annotation timeline. The authors' gaze-target labels (`P{n} Gaze`, values 0/1/2) were
     computed from the gaze, so the gaze angles must separate the label classes best at lag 0 if
     the released gaze file and the annotation file share a row index. Measured as the
     between-class share of gaze variance (eta^2, both angles together, so the unresolved column
     order does not matter), at lags up to +-130 s. Together with A4 (audio vs the same
     annotation timeline), a verified A5a links gaze to audio transitively.
A5b  Gaze vs audio directly, through behaviour. A person's gaze speed co-varies with their own
     speech energy. The latency of that coupling is behavioural and varies, so A5b can only detect
     gross offsets: a session whose coupling lag departs from the other sessions'.

Lag sign: gaze frame = reference frame + lag. A positive lag means the gaze events come later.

What this cannot show: frame-accurate gaze-audio synchrony. A5a holds by construction if the
authors labelled the same file, so it verifies the release (no cut, offset or drift between the
gaze and annotation files), not the recording hardware. The +0.15 s audio-label lead (A4, D10)
leaves the annotation index and audio time uncertain relative to each other by about that much.

Unusable gaze samples (missing or above the 1000 deg/s limit, `causal_validity_mask`) are left
out. Energy envelopes are computed in memory for this check only and are not features.

Run from the repository root (writes data/metadata/verification/multi_tpc_gaze_alignment.json):
    uv run python -m mba_ml.data.gaze_alignment
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags

from mba_ml.data.audio_alignment import DATA_SUBDIR, FPS, SLOTS, log_energy, read_wav_header
from mba_ml.features.eye.causal_gaze import causal_validity_mask
from mba_ml.features.eye.gaze import load_gaze

# ---- Pre-registered criteria (2026-12-21). Changing any value changes CRITERIA_SHA256. ----------
SEARCH_S = 130.0  # as A4; covers the largest length mismatch outside 02-11-2022 S2
WINDOW_S = 120.0
WINDOW_STEP_S = 60.0
MIN_OVERLAP = 0.8  # share of the shorter series a scored lag must overlap
BACKGROUND_EXCLUSION_S = 10.0  # background = lags further than this from the peak
MIN_CLASS_S = 10.0  # a segment is informative if >= 2 label classes each cover this much valid gaze
CLEAR_MIN_RATIO = 1.5  # peak / largest background value
# A5a limits: the protocol's A5 limits (warning above 0.1 s, exclusion above 0.5 s), applied to the
# start lag, the change between the first and last thirds, and the spread of window lags.
A5A_WARN_S = 0.1
A5A_EXCLUDE_S = 0.5
MIN_CLEAR_WINDOW_SHARE = 0.8  # fewer clear windows: unverified (weak evidence, not misalignment)
# A5b (behavioural screen).
A5B_MAX_REFERENCE_LAG_S = 2.0  # dataset coupling must peak this close to zero to be informative
A5B_MAX_DEVIATION_S = 0.5  # a clear session lag further than this from the others contradicts
MIN_SPEECH_S = 10.0  # a slot joins A5b only with this much labelled speech (`P{n} audio` != 0)
# Negative control: sessions whose gaze is known to belong elsewhere. They are evaluated but kept
# out of the A5b reference. If any of their recordings is verified, A5 cannot tell aligned from
# misaligned gaze, and no recording counts as verified.
NEGATIVE_CONTROLS = ("02-11-2022_S2",)  # gaze files are byte-identical copies of 01-28-2022 S2
CRITERIA_DATE = "2026-12-21"


def criteria() -> dict:
    """The acceptance criteria as plain values. Their hash is pinned by a test."""
    return {
        "date": CRITERIA_DATE,
        "fps": FPS,
        "search_s": SEARCH_S,
        "window_s": WINDOW_S,
        "window_step_s": WINDOW_STEP_S,
        "min_overlap": MIN_OVERLAP,
        "background_exclusion_s": BACKGROUND_EXCLUSION_S,
        "min_class_s": MIN_CLASS_S,
        "clear_min_ratio": CLEAR_MIN_RATIO,
        "a5a_warn_s": A5A_WARN_S,
        "a5a_exclude_s": A5A_EXCLUDE_S,
        "min_clear_window_share": MIN_CLEAR_WINDOW_SHARE,
        "a5b_max_reference_lag_s": A5B_MAX_REFERENCE_LAG_S,
        "a5b_max_deviation_s": A5B_MAX_DEVIATION_S,
        "min_speech_s": MIN_SPEECH_S,
        "negative_controls": list(NEGATIVE_CONTROLS),
        "lag_sign": "gaze frame = reference frame + lag",
    }


def criteria_fingerprint() -> str:
    return hashlib.sha256(json.dumps(criteria(), sort_keys=True).encode()).hexdigest()


CRITERIA_SHA256 = criteria_fingerprint()


# ----------------------------------------------------------------------------------------------
# Lag profiles


def _xcorr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """sum_t x[t + k] * y[t] for every k of correlation_lags(len(x), len(y))."""
    return correlate(x, y, mode="full", method="fft")


def _select(full: np.ndarray, n_x: int, n_y: int, lags: np.ndarray) -> np.ndarray:
    k = correlation_lags(n_x, n_y, mode="full")
    out = np.zeros(len(lags))
    ok = (lags >= k[0]) & (lags <= k[-1])
    out[ok] = full[lags[ok] - k[0]]
    return out


def eta2_profile(
    gaze: np.ndarray,
    labels: np.ndarray,
    offset: int,
    max_lag: int,
    min_overlap: int | None = None,
    classes: tuple = (0, 1, 2),
    min_class_s: float = MIN_CLASS_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Between-class share of 2-D gaze variance, pairing gaze[t + offset + L] with labels[t].

    Rows with NaN gaze are left out. Swapping the two gaze columns leaves the result unchanged.
    A lag is NaN unless at least `min_overlap` valid pairs (default MIN_OVERLAP * the shorter
    length) overlap and two classes each have `min_class_s` of valid pairs (A5 uses MIN_CLASS_S;
    the argument exists only so that the revised proposal, A5-R, can reuse this function).
    """
    gaze = np.asarray(gaze, float)
    labels = np.asarray(labels)
    valid = np.isfinite(gaze).all(axis=1)
    g = np.where(valid[:, None], gaze, 0.0)
    w = valid.astype(float)
    if min_overlap is None:
        min_overlap = round(MIN_OVERLAP * min(int(valid.sum()), len(labels)))
    lags = np.arange(-max_lag, max_lag + 1)
    want = lags + offset
    n_x, n_y = len(g), len(labels)

    indicators = [(labels == c).astype(float) for c in classes]
    any_class = np.sum(indicators, axis=0)
    sq = (g**2).sum(axis=1)
    n_total = _select(_xcorr(w, any_class), n_x, n_y, want)
    q = _select(_xcorr(sq, any_class), n_x, n_y, want)
    s_total = np.zeros((len(lags), 2))
    between = np.zeros(len(lags))
    big_classes = np.zeros(len(lags), dtype=int)
    for ind in indicators:
        n_c = _select(_xcorr(w, ind), n_x, n_y, want)
        s_c = np.column_stack([_select(_xcorr(g[:, j], ind), n_x, n_y, want) for j in (0, 1)])
        s_total += s_c
        with np.errstate(invalid="ignore", divide="ignore"):
            between += np.where(n_c > 0, (s_c**2).sum(axis=1) / n_c, 0.0)
        big_classes += n_c >= min_class_s * FPS
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = (s_total**2).sum(axis=1) / n_total
        eta2 = (between - centre) / (q - centre)
    ok = (n_total >= max(min_overlap, 2)) & (big_classes >= 2) & (q - centre > 1e-9)
    return lags, np.where(ok, eta2, np.nan)


def masked_corr_profile(
    x: np.ndarray, y: np.ndarray, offset: int, max_lag: int, min_overlap: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r between x[t + offset + L] and y[t]; NaN in x or y is left out of the pairs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    wx, wy = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    x0, y0 = np.nan_to_num(x), np.nan_to_num(y)
    if min_overlap is None:
        min_overlap = round(MIN_OVERLAP * min(int(wx.sum()), int(wy.sum())))
    lags = np.arange(-max_lag, max_lag + 1)
    want = lags + offset
    n_x, n_y = len(x), len(y)

    def sel(a, b):
        return _select(_xcorr(a, b), n_x, n_y, want)

    n = sel(wx, wy)
    sx, sxx = sel(x0, wy), sel(x0**2, wy)
    sy, syy = sel(wx, y0), sel(wx, y0**2)
    sxy = sel(x0, y0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        var = (sxx - sx**2 / n) * (syy - sy**2 / n)
        r = cov / np.sqrt(var)
    ok = (n >= max(min_overlap, 2)) & (var > 1e-12)
    return lags, np.where(ok, r, np.nan)


def peak(lags: np.ndarray, profile: np.ndarray) -> dict:
    """Highest value and whether it is clear: CLEAR_MIN_RATIO times every lag > 10 s away."""
    if profile is None or not np.isfinite(profile).any():
        return {"lag_s": None, "value": None, "ratio": None, "clear": False}
    i = int(np.nanargmax(profile))
    top = float(profile[i])
    far = (np.abs(lags - lags[i]) > BACKGROUND_EXCLUSION_S * FPS) & np.isfinite(profile)
    out = {"lag_s": round(int(lags[i]) / FPS, 3), "value": round(top, 4)}
    if far.sum() < BACKGROUND_EXCLUSION_S * FPS or top <= 0:
        return out | {"ratio": None, "clear": False}
    background = float(profile[far].max())
    ratio = top / background if background > 0 else float("inf")
    return out | {
        "ratio": round(min(ratio, 1e6), 2),
        "clear": bool(ratio >= CLEAR_MIN_RATIO),
    }


# ----------------------------------------------------------------------------------------------
# A5a: gaze vs annotation timeline, per recording


def gaze_label_lags(gaze: np.ndarray, labels: np.ndarray) -> dict:
    """Whole-file, thirds and window lags of one recording."""
    search = round(SEARCH_S * FPS)
    whole = peak(*eta2_profile(gaze, labels, 0, search))
    common = min(len(gaze), len(labels))
    third = common // 3

    def segment(lo: int, hi: int) -> dict:
        return peak(*eta2_profile(gaze, labels[lo:hi], lo, search, round(MIN_OVERLAP * (hi - lo))))

    size, step = round(WINDOW_S * FPS), round(WINDOW_STEP_S * FPS)
    windows = [
        {"start_s": round(lo / FPS, 1)} | segment(lo, lo + size)
        for lo in range(0, max(common - size, 0) + 1, step)
    ]
    return {
        "common_frames": int(common),
        "whole": whole,
        "first_third": segment(0, third),
        "last_third": segment(common - third, common),
        "windows": windows,
    }


def gaze_label_verdict(lags: dict) -> dict:
    """Pre-registered A5a decision for one recording."""
    first, last, whole = lags["first_third"], lags["last_third"], lags["whole"]
    windows = lags["windows"]
    clear = [w["lag_s"] for w in windows if w["clear"]]
    spread = round(max(clear) - min(clear), 3) if clear else None
    out = {"clear_windows": f"{len(clear)} of {len(windows)}", "window_lag_spread_s": spread}
    if not (first["clear"] and last["clear"]):
        reasons = ["no clear match in the first or last third"]
        return out | {"status": "unverified", "lag_change_s": None, "reasons": reasons}
    change = round(abs(last["lag_s"] - first["lag_s"]), 3)
    worst = max(abs(first["lag_s"]), change, spread or 0.0)
    if worst > A5A_EXCLUDE_S:
        status, reasons = "exclude", [f"lag or lag change up to {worst:.2f} s"]
    elif not whole["clear"] or len(clear) < MIN_CLEAR_WINDOW_SHARE * max(len(windows), 1):
        status, reasons = "unverified", ["too few clear windows or no clear whole-file match"]
    elif abs(whole["lag_s"]) > A5A_EXCLUDE_S:
        status, reasons = "exclude", [f"whole-file lag {whole['lag_s']:+.2f} s"]
    elif max(worst, abs(whole["lag_s"])) > A5A_WARN_S:
        status, reasons = "warning", ["lag between 0.1 and 0.5 s"]
    else:
        status, reasons = "verified", []
    return out | {"status": status, "lag_change_s": change, "reasons": reasons}


# ----------------------------------------------------------------------------------------------
# A5b: behavioural screen, per session


def log_gaze_speed(gaze: np.ndarray) -> np.ndarray:
    """log10 of combined angular speed (deg/s); NaN where this or the previous sample is bad."""
    valid = causal_validity_mask(gaze)
    g = np.where(valid[:, None], np.asarray(gaze, float), np.nan)
    speed = np.full(len(g), np.nan)
    speed[1:] = np.linalg.norm(np.diff(g, axis=0), axis=1) * FPS
    return np.log10(speed + 1.0)


def coupling_profile(
    gaze: np.ndarray, energy: np.ndarray, speaking_frames: int
) -> np.ndarray | None:
    """r(gaze speed[t + L], own speech energy[t]); None with less than MIN_SPEECH_S of speech."""
    if speaking_frames < MIN_SPEECH_S * FPS:
        return None
    return masked_corr_profile(log_gaze_speed(gaze), energy, 0, round(SEARCH_S * FPS))[1]


def _nanmean(profiles: list) -> np.ndarray | None:
    profiles = [p for p in profiles if p is not None]
    if not profiles:
        return None
    stack = np.array(profiles)
    count = np.isfinite(stack).sum(axis=0)
    return np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)


def behaviour_reference(
    session_profiles: dict[str, np.ndarray | None], controls: tuple = ()
) -> dict:
    """Dataset-level coupling, and the leave-one-session-out reference lag of every session.

    The sign is fixed by the pooled profile's largest |r|. The screen is informative only if the
    pooled coupling peaks within A5B_MAX_REFERENCE_LAG_S of zero with a clear peak.
    """
    lags = np.arange(-round(SEARCH_S * FPS), round(SEARCH_S * FPS) + 1)
    pool = {k: p for k, p in session_profiles.items() if k not in controls}
    pooled = _nanmean(list(pool.values()))
    if pooled is None or not np.isfinite(pooled).any():
        return {"informative": False, "reason": "no coupling profiles", "sign": None}
    i = int(np.nanargmax(np.abs(pooled)))
    sign = 1.0 if pooled[i] >= 0 else -1.0
    overall = peak(lags, sign * pooled)
    informative = bool(overall["clear"] and abs(overall["lag_s"]) <= A5B_MAX_REFERENCE_LAG_S)
    loso = {}
    for key in session_profiles:
        rest = _nanmean([p for k, p in pool.items() if k != key])
        loso[key] = None if rest is None else peak(lags, sign * rest)["lag_s"]
    return {
        "informative": informative,
        "sign": sign,
        "pooled": overall,
        "loso_reference_lag_s": loso,
        "reason": None if informative else "pooled coupling not clear or not near zero lag",
    }


def behaviour_verdict(profile: np.ndarray | None, sign: float, reference_lag: float | None) -> dict:
    """consistent, contradicts or uninformative (only `contradicts` changes a status)."""
    lags = np.arange(-round(SEARCH_S * FPS), round(SEARCH_S * FPS) + 1)
    if profile is None or reference_lag is None:
        return {"status": "uninformative", "lag_s": None, "deviation_s": None}
    p = peak(lags, sign * profile)
    if not p["clear"]:
        return {"status": "uninformative", "lag_s": p["lag_s"], "deviation_s": None}
    deviation = round(abs(p["lag_s"] - reference_lag), 3)
    status = "contradicts" if deviation > A5B_MAX_DEVIATION_S else "consistent"
    return {"status": status, "lag_s": p["lag_s"], "deviation_s": deviation, "ratio": p["ratio"]}


# ----------------------------------------------------------------------------------------------
# Combined status, preconditions and report


def recording_status(a4_status: str, a5a: str, a5b: str) -> str:
    """Pre-registered combination for one recording (session x slot)."""
    if a4_status != "verified":
        return "not_eligible"
    if a5a == "exclude" or a5b == "contradicts":
        return "exclude"
    if a5a == "unverified":
        return "unverified"
    return "warning" if a5a == "warning" else "verified"


def timeline_preconditions(lengths: dict, a4_session: dict) -> dict:
    """What can be compared at all: stream lengths, audio boundaries and slot clock drift.

    These do not prove alignment (protocol: equal lengths never do); they bound what A5 can see.
    """
    ann = lengths["annotation"]
    gaze = {k: v - ann for k, v in lengths.items() if k.startswith("gaze_")}
    headers = a4_session["wav_headers"]
    drift = [
        abs(p["drift_ppm"])
        for p in a4_session.get("slot_sync", {}).get("pairs", {}).values()
        if "drift_ppm" in p
    ]
    trim = a4_session.get("trim_boundaries")
    return {
        "timestamps_in_files": False,
        "gaze_minus_annotation_frames": gaze,
        "audio_samples_per_frame": {s: h["sample_rate"] / FPS for s, h in headers.items()},
        "integer_samples_per_frame": all(h["sample_rate"] % FPS == 0 for h in headers.values()),
        "max_slot_drift_ppm": round(max(drift), 1) if drift else None,
        "a4_trim_end_frame": None if trim is None else trim["end_frame_exclusive"],
    }


def _gaze_path(data_root: Path, date: str, session: int, slot: str) -> Path:
    matches = sorted((data_root / f"Gaze/{date}").glob(f"Session_{session}_{slot}_*.txt"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one gaze file for {date} S{session} {slot}")
    return matches[0]


def audit(data_root: Path, sessions: dict, a4: dict, controls: tuple = NEGATIVE_CONTROLS) -> dict:
    """A5 for every A4-verified session. `sessions`: key -> length_frames; `a4`: A4 sessions."""
    per_session, profiles = {}, {}
    for key, lengths in sessions.items():
        date, s = key.split("_S")
        a4_session = a4[key]
        entry = {
            "a4_status": a4_session["alignment_status"],
            "preconditions": timeline_preconditions(lengths, a4_session),
        }
        if a4_session["alignment_status"] != "verified":
            per_session[key] = entry
            continue
        annotation = pd.read_csv(
            data_root / f"AudioGazeGBack/{date}_Session_{s}_audio_gaze_gback.csv",
            usecols=[f"P{pc} {kind}" for pc in (1, 2, 3) for kind in ("Gaze", "audio")],
        )
        recordings, coupling = {}, []
        for pc, slot in enumerate(SLOTS, start=1):
            gaze = load_gaze(_gaze_path(data_root, date, int(s), slot))
            masked = np.where(causal_validity_mask(gaze)[:, None], gaze, np.nan)
            lags = gaze_label_lags(masked, annotation[f"P{pc} Gaze"].to_numpy())
            recordings[slot] = {"a5a": lags | {"verdict": gaze_label_verdict(lags)}}
            wav = data_root / f"Audio/{date}/Session_{s}_{slot}_audio.wav"
            header = read_wav_header(wav)
            energy = log_energy(wav, header["sample_rate"], header["frames"])
            speaking = int((annotation[f"P{pc} audio"] != 0).sum())
            coupling.append(coupling_profile(gaze, energy, speaking))
        profiles[key] = _nanmean(coupling)
        per_session[key] = entry | {"recordings": recordings}

    reference = behaviour_reference(profiles, controls)
    for key, profile in profiles.items():
        if reference["informative"]:
            b = behaviour_verdict(
                profile, reference["sign"], reference["loso_reference_lag_s"][key]
            )
        else:
            b = {"status": "uninformative", "lag_s": None, "deviation_s": None}
        per_session[key]["a5b"] = b
        for rec in per_session[key]["recordings"].values():
            rec["status"] = recording_status(
                "verified", rec["a5a"]["verdict"]["status"], b["status"]
            )
    control_statuses = [
        rec["status"]
        for key in controls
        if key in profiles
        for rec in per_session[key]["recordings"].values()
    ]
    discriminates = None if not control_statuses else "verified" not in control_statuses
    if discriminates is False:
        for key in profiles:
            for rec in per_session[key]["recordings"].values():
                if rec["status"] == "verified":
                    rec["status"] = "unverified"
    for key in controls:
        if key in per_session:
            per_session[key]["negative_control"] = True
    return {
        "sessions": per_session,
        "a5b_reference": reference,
        "negative_control": {"sessions": list(controls), "discriminates": discriminates},
    }


def build_report(
    data_root: Path, sessions: dict, a4: dict, controls: tuple = NEGATIVE_CONTROLS
) -> dict:
    return {
        "dataset": "multi_tpc",
        "check": "A5 gaze-to-audio alignment",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "criteria": criteria(),
        "criteria_sha256": CRITERIA_SHA256,
        **audit(data_root, sessions, a4, controls),
    }


def main() -> None:
    from mba_ml.data.verify import METADATA_DIR, data_dir

    verification = METADATA_DIR / "verification"
    sessions = json.loads((verification / "multi_tpc.json").read_text(encoding="utf-8"))
    a4 = json.loads((verification / "multi_tpc_audio_alignment.json").read_text(encoding="utf-8"))
    lengths = {key: s["length_frames"] for key, s in sessions["sessions"].items()}
    report = build_report(data_dir() / DATA_SUBDIR, lengths, a4["sessions"])
    out = verification / "multi_tpc_gaze_alignment.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"criteria {CRITERIA_SHA256[:12]}  written to {out}")


if __name__ == "__main__":
    main()
