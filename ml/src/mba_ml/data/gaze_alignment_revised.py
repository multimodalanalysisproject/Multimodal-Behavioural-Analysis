"""A5-R: revised gaze-to-audio alignment check. POST-HOC PROPOSAL, pending independent review.

Proposed 2026-12-21 after the original A5 (`gaze_alignment.py`, criteria 7f8c9f0f...) left 48 of
54 recordings unverified. A5 and its results stay as they are; A5-R would be reported next to them.
These criteria were written after seeing A5's results and a label-availability analysis of the
real recordings (no alignment statistic). They are fixed here, with a pinned hash, before A5-R is
run on any real recording. `main` refuses to run on real data until review is recorded.

What changes against A5 (the statistic, eta^2 of gaze against the gaze-target labels, and the
clear-peak rule are the same):
1. Power. Windows are 240 s (or a third of the recording if shorter), step half a window, and a
   segment is scorable with 5 s of valid gaze in each of two classes (A5: 120 s and 10 s).
2. Aggregation. A5 excluded a recording when any two clear windows differed by more than 0.5 s,
   so one spurious window decided it. A5-R measures windows against the whole-file lag and needs
   corroboration: an exclusion needs a fault seen in at least two non-overlapping windows that
   agree with each other, a significant drift trend, or a whole-file offset supported by windows.
   A single discordant window can only block verification (if strong), never exclude.
3. Untestable vs inconclusive. A recording whose labels carry too little information is called
   untestable, not unverified-for-unknown-reasons. Neither is ever treated as verified.
4. Sensitivity (positive control). A recording can be verified only if a 1 s offset injected in
   memory into its own gaze is found at +1 s. This shows that its evidence resolves the protocol's
   limit, rather than assuming so.
Unchanged: the protocol limits (warning > 0.1 s, exclusion > 0.5 s), A5b (behavioural screen),
the negative control (02-11-2022 S2; if any control recording verifies, nothing verifies), and
A4 as the entry condition. The three A5 exclusions stay excluded whatever A5-R finds, until an
independent reviewer approves a change.

Lag sign: gaze frame = label frame + lag (positive: gaze events come later).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from mba_ml.data import gaze_alignment as a5
from mba_ml.data.audio_alignment import DATA_SUBDIR, FPS, SLOTS, log_energy, read_wav_header
from mba_ml.features.eye.causal_gaze import causal_validity_mask
from mba_ml.features.eye.gaze import load_gaze

# ---- Proposed criteria (2026-12-21). Changing any value changes CRITERIA_SHA256. ---------------
REVIEW_STATUS = "proposed; pending independent review"
CRITERIA_DATE = "2026-12-21"
SEARCH_S = a5.SEARCH_S  # 130 s, unchanged
CLEAR_MIN_RATIO = a5.CLEAR_MIN_RATIO  # 1.5, unchanged (peak / largest value > 10 s away)
WARN_S = a5.A5A_WARN_S  # 0.1 s, protocol limit, unchanged
EXCLUDE_S = a5.A5A_EXCLUDE_S  # 0.5 s, protocol limit, unchanged
WINDOW_S = 240.0  # longer windows (A5: 120 s)
MIN_WINDOW_S = 60.0  # short recordings: window = max(this, a third of the recording)
MIN_CLASS_S = 5.0  # valid gaze per class, two classes needed (A5: 10 s)
MIN_SCORABLE_WINDOWS = 3  # fewer: untestable
CONCORDANT_S = 0.1  # a clear window within this of the whole-file lag supports it
MIN_CONCORDANT_INDEPENDENT = 2  # non-overlapping concordant windows needed to verify
MIN_CONCORDANT_SHARE = 2 / 3  # of clear windows
STRONG_RATIO = 3.0  # an isolated discordant window this clear blocks verification
DRIFT_MIN_WINDOWS = 4  # clear windows within DRIFT_NEAR_S of the whole-file lag
DRIFT_NEAR_S = 5.0
DRIFT_ALPHA = 0.05  # Theil-Sen slope CI must exclude zero
INJECTED_OFFSET_S = 1.0  # positive control: must be recovered within CONCORDANT_S
NEGATIVE_CONTROLS = a5.NEGATIVE_CONTROLS
# A5 exclusions kept whatever A5-R finds, until a change is independently approved.
A5_EXCLUSIONS_RETAINED = (
    ("03-11-2022_S1", "PC_1"),
    ("03-11-2022_S1", "PC_3"),
    ("03-11-2022_S2", "PC_1"),
)
A5_CRITERIA_SHA256 = "7f8c9f0f7b63d48704fc1500ffafecbc0231e688df0371aaf37f76073ef02890"


def criteria() -> dict:
    return {
        "check": "A5-R",
        "status": REVIEW_STATUS,
        "date": CRITERIA_DATE,
        "supersedes_nothing": "A5 results and criteria are kept and reported alongside",
        "a5_criteria_sha256": A5_CRITERIA_SHA256,
        "fps": FPS,
        "search_s": SEARCH_S,
        "clear_min_ratio": CLEAR_MIN_RATIO,
        "warn_s": WARN_S,
        "exclude_s": EXCLUDE_S,
        "window_s": WINDOW_S,
        "min_window_s": MIN_WINDOW_S,
        "window_step": "half a window",
        "min_class_s": MIN_CLASS_S,
        "min_scorable_windows": MIN_SCORABLE_WINDOWS,
        "concordant_s": CONCORDANT_S,
        "min_concordant_independent": MIN_CONCORDANT_INDEPENDENT,
        "min_concordant_share": round(MIN_CONCORDANT_SHARE, 6),
        "strong_ratio": STRONG_RATIO,
        "drift_min_windows": DRIFT_MIN_WINDOWS,
        "drift_near_s": DRIFT_NEAR_S,
        "drift_alpha": DRIFT_ALPHA,
        "injected_offset_s": INJECTED_OFFSET_S,
        "negative_controls": list(NEGATIVE_CONTROLS),
        "a5_exclusions_retained": [list(x) for x in A5_EXCLUSIONS_RETAINED],
        "a5b": "unchanged from A5",
        "lag_sign": "gaze frame = label frame + lag",
    }


def criteria_fingerprint() -> str:
    return hashlib.sha256(json.dumps(criteria(), sort_keys=True).encode()).hexdigest()


CRITERIA_SHA256 = criteria_fingerprint()


# ----------------------------------------------------------------------------------------------
# Evidence


def _segment_peak(gaze: np.ndarray, labels: np.ndarray, lo: int, hi: int) -> dict:
    search = round(SEARCH_S * FPS)
    lags, prof = a5.eta2_profile(
        gaze, labels[lo:hi], lo, search, round(a5.MIN_OVERLAP * (hi - lo)), min_class_s=MIN_CLASS_S
    )
    p = a5.peak(lags, prof)
    return p | {"scorable": bool(np.isfinite(prof).any())}


def window_length(common: int) -> int:
    return int(min(round(WINDOW_S * FPS), max(round(MIN_WINDOW_S * FPS), common // 3)))


def evidence(gaze: np.ndarray, labels: np.ndarray) -> dict:
    """Whole-file, thirds and window peaks of one recording (masked gaze, labels)."""
    labels = np.asarray(labels)
    search = round(SEARCH_S * FPS)
    lags, prof = a5.eta2_profile(gaze, labels, 0, search, min_class_s=MIN_CLASS_S)
    whole = a5.peak(lags, prof) | {"scorable": bool(np.isfinite(prof).any())}
    common = min(len(gaze), len(labels))
    third = common // 3
    size = window_length(common)
    step = max(size // 2, 1)
    windows = [
        {"start_s": round(lo / FPS, 1), "end_s": round((lo + size) / FPS, 1)}
        | _segment_peak(gaze, labels, lo, lo + size)
        for lo in range(0, max(common - size, 0) + 1, step)
    ]
    return {
        "common_frames": int(common),
        "window_frames": size,
        "whole": whole,
        "first_third": _segment_peak(gaze, labels, 0, third),
        "last_third": _segment_peak(gaze, labels, common - third, common),
        "windows": windows,
    }


def _independent(windows: list[dict]) -> int:
    """Largest number of pairwise non-overlapping windows (greedy by end time is optimal)."""
    count, end = 0, -np.inf
    for w in sorted(windows, key=lambda w: w["end_s"]):
        if w["start_s"] >= end:
            count, end = count + 1, w["end_s"]
    return count


def corroborated_discordance(discordant: list[dict]) -> dict | None:
    """A group of discordant windows that agree within CONCORDANT_S and do not all overlap."""
    best = None
    for w in discordant:
        group = [v for v in discordant if abs(v["lag_s"] - w["lag_s"]) <= CONCORDANT_S]
        if _independent(group) >= 2 and (best is None or len(group) > len(best)):
            best = group
    if best is None:
        return None
    return {"lag_s": float(np.median([v["lag_s"] for v in best])), "windows": len(best)}


def drift_trend(clear: list[dict], reference: float, duration_s: float) -> dict | None:
    near = [w for w in clear if abs(w["lag_s"] - reference) <= DRIFT_NEAR_S]
    if len(near) < DRIFT_MIN_WINDOWS:
        return None
    centre = np.array([(w["start_s"] + w["end_s"]) / 2 for w in near])
    lag = np.array([w["lag_s"] for w in near])
    if np.ptp(centre) == 0:
        return None
    slope, _, low, high = theilslopes(lag, centre, alpha=1 - DRIFT_ALPHA)
    return {
        "change_s": round(float(slope * duration_s), 3),
        "significant": bool(low > 0 or high < 0),
        "windows": len(near),
    }


def verdict(ev: dict, sensitive: bool | None = None) -> dict:
    """Proposed A5-R decision for one recording; `sensitive` is the injected-offset result."""
    whole, windows = ev["whole"], ev["windows"]
    scorable = [w for w in windows if w["scorable"]]
    clear = [w for w in windows if w["clear"]]
    info = {
        "scorable_windows": f"{len(scorable)} of {len(windows)}",
        "clear_windows": len(clear),
    }

    def out(status: str, *reasons: str, **extra) -> dict:
        return info | extra | {"status": status, "reasons": list(reasons)}

    if not whole["scorable"] or len(scorable) < MIN_SCORABLE_WINDOWS:
        return out("untestable", "too little label information (classes too unbalanced)")
    if not whole["clear"]:
        return out("inconclusive", "no clear whole-file match")
    ref = whole["lag_s"]
    concordant = [w for w in clear if abs(w["lag_s"] - ref) <= CONCORDANT_S]
    discordant = [w for w in clear if abs(w["lag_s"] - ref) > EXCLUDE_S]
    duration = ev["common_frames"] / FPS
    cut = corroborated_discordance(discordant)
    drift = drift_trend(clear, ref, duration)
    first, last = ev["first_third"], ev["last_third"]
    extra = {
        "whole_lag_s": ref,
        "concordant_windows": len(concordant),
        "concordant_independent": _independent(concordant),
        "discordant_windows": len(discordant),
        "corroborated_discordance": cut,
        "drift": drift,
    }
    # Exclusion: a fault seen in more than one independent piece of evidence.
    supported = _independent(concordant) >= MIN_CONCORDANT_INDEPENDENT
    if abs(ref) > EXCLUDE_S and supported:
        return out("exclude", f"whole-file offset {ref:+.2f} s, supported by windows", **extra)
    if cut is not None:
        return out("exclude", f"windows agree on a second lag {cut['lag_s']:+.2f} s", **extra)
    if drift is not None and drift["significant"] and abs(drift["change_s"]) > EXCLUDE_S:
        return out("exclude", f"lag drifts {drift['change_s']:+.2f} s", **extra)
    thirds_change = None
    if first["clear"] and last["clear"]:
        thirds_change = round(last["lag_s"] - first["lag_s"], 3)
        moved = last if abs(last["lag_s"] - ref) > abs(first["lag_s"] - ref) else first
        support = [w for w in discordant if abs(w["lag_s"] - moved["lag_s"]) <= CONCORDANT_S]
        if abs(thirds_change) > EXCLUDE_S and support:
            return out(
                "exclude", f"thirds differ by {thirds_change:+.2f} s, window-supported", **extra
            )
    extra["thirds_change_s"] = thirds_change
    if abs(ref) > EXCLUDE_S:
        return out("inconclusive", "whole-file offset not supported by windows", **extra)
    # Verification needs enough independent support and no strong contrary evidence.
    if _independent(concordant) < MIN_CONCORDANT_INDEPENDENT:
        return out(
            "inconclusive", "too few independent windows support the whole-file lag", **extra
        )
    if len(concordant) < MIN_CONCORDANT_SHARE * len(clear):
        return out("inconclusive", "clear windows disagree with the whole-file lag", **extra)
    if any(w["ratio"] is not None and w["ratio"] >= STRONG_RATIO for w in discordant):
        return out("inconclusive", "a strong discordant window needs review", **extra)
    if thirds_change is not None and abs(thirds_change) > EXCLUDE_S:
        return out("inconclusive", "thirds differ, not supported by windows", **extra)
    if sensitive is False:
        return out("inconclusive", "an injected 1 s offset was not recovered", **extra)
    concordant_lag = float(np.median([w["lag_s"] for w in concordant]))
    drift_change = abs(drift["change_s"]) if drift and drift["significant"] else 0.0
    thirds_abs = abs(thirds_change) if thirds_change is not None else 0.0
    worst = max(abs(ref), abs(concordant_lag), drift_change, thirds_abs)
    if worst > WARN_S:
        return out("warning", f"lag up to {worst:.2f} s", **extra)
    return out("verified", **extra)


def inject_offset(gaze: np.ndarray, seconds: float) -> np.ndarray:
    """In-memory copy whose gaze events come `seconds` later (NaN padding at the start)."""
    n = round(seconds * FPS)
    pad = np.full((n, gaze.shape[1]), np.nan)
    return np.vstack([pad, gaze])


def sensitivity(gaze: np.ndarray, labels: np.ndarray, reference: float | None) -> bool | None:
    """Positive control: is a 1 s offset injected into this recording found at +1 s?"""
    if reference is None:
        return None
    lags, prof = a5.eta2_profile(
        inject_offset(gaze, INJECTED_OFFSET_S),
        labels,
        0,
        round(SEARCH_S * FPS),
        min_class_s=MIN_CLASS_S,
    )
    p = a5.peak(lags, prof)
    target = reference + INJECTED_OFFSET_S
    return bool(p["clear"] and abs(p["lag_s"] - target) <= CONCORDANT_S)


def assess(gaze: np.ndarray, labels: np.ndarray) -> dict:
    """Evidence, positive control and verdict for one recording (gaze already masked)."""
    ev = evidence(gaze, labels)
    sens = sensitivity(gaze, labels, ev["whole"]["lag_s"] if ev["whole"]["clear"] else None)
    return ev | {"sensitive_to_1s": sens, "verdict": verdict(ev, sens)}


def recording_status(a4_status: str, a5r: str, a5b: str, a5_retained: bool) -> str:
    if a4_status != "verified":
        return "not_eligible"
    if a5_retained:
        return "exclude"  # A5 exclusion kept until an approved change
    if a5r == "exclude" or a5b == "contradicts":
        return "exclude"
    if a5r in ("untestable", "inconclusive"):
        return a5r
    return a5r  # warning or verified


# ----------------------------------------------------------------------------------------------
# Synthetic recordings (also used by the tests and the power study)


TARGET_MEANS = np.array([[0.0, 0.0], [-20.0, 3.0], [18.0, -4.0]])


def simulate_labels(seconds: float, shares=(0.85, 0.10, 0.05), dwell_s=(0.3, 2.0), seed=0):
    """Gaze-target labels with the given class shares and uniform dwell times."""
    rng = np.random.default_rng(seed)
    out, t = np.zeros(round(seconds * FPS), dtype=int), 0
    while t < len(out):
        length = max(1, round(rng.uniform(*dwell_s) * FPS))
        out[t : t + length] = rng.choice(3, p=np.asarray(shares) / np.sum(shares))
        t += length
    return out


def simulate_gaze(labels: np.ndarray, noise: float = 6.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return TARGET_MEANS[labels] + rng.normal(0, noise, (len(labels), 2))


def with_drift(gaze: np.ndarray, rate: float) -> np.ndarray:
    """Gaze clock `rate` fast (0.001 = 0.1%)."""
    t = np.arange(0, len(gaze), 1 + rate)
    return np.column_stack([np.interp(t, np.arange(len(gaze)), gaze[:, j]) for j in (0, 1)])


def with_cut(gaze: np.ndarray, at_s: float, seconds: float) -> np.ndarray:
    lo = round(at_s * FPS)
    return np.delete(gaze, np.s_[lo : lo + round(seconds * FPS)], axis=0)


def with_stray_window(
    gaze: np.ndarray,
    labels: np.ndarray,
    start_s: float,
    length_s: float,
    lag_s: float,
    scale: float = 0.5,
    noise: float = 12.0,
    seed=2,
) -> np.ndarray:
    """Replace one stretch with gaze that follows the labels at a wrong lag (weak by default)."""
    rng = np.random.default_rng(seed)
    out = gaze.copy()
    lo, n, k = round(start_s * FPS), round(length_s * FPS), round(lag_s * FPS)
    src = np.clip(np.arange(lo, lo + n) - k, 0, len(labels) - 1)
    out[lo : lo + n] = scale * TARGET_MEANS[labels[src]] + rng.normal(0, noise, (n, 2))
    return out


def with_noisy_windows(gaze: np.ndarray, spans_s: list, noise: float = 40.0, seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = gaze.copy()
    for a, b in spans_s:
        lo, hi = round(a * FPS), round(b * FPS)
        out[lo:hi] = rng.normal(0, noise, (hi - lo, 2))
    return out


def scenarios(seconds: float = 900.0, seed: int = 0) -> dict:
    """Named synthetic recordings: (gaze, labels, expected A5-R outcome set)."""
    lab = simulate_labels(seconds, seed=seed)
    g = simulate_gaze(lab, seed=seed + 100)
    weak = simulate_labels(seconds, shares=(0.995, 0.004, 0.001), seed=seed)
    other = simulate_labels(seconds, seed=seed + 50)
    balanced = simulate_labels(seconds, shares=(1, 1, 1), dwell_s=(0.5, 4.0), seed=seed)
    gb = simulate_gaze(balanced, noise=3.0, seed=seed + 100)
    sparse = simulate_labels(seconds, shares=(0.97, 0.02, 0.01), seed=seed)
    ok = {"verified"}
    return {
        "aligned_balanced": (gb, balanced, ok),
        "stray_window_balanced": (
            with_stray_window(gb, balanced, seconds / 3, 120, -40.0, scale=1.0, noise=3.0),
            balanced,
            {"verified", "inconclusive"},
        ),
        "sparse_labels_aligned": (
            simulate_gaze(sparse, seed=seed + 100),
            sparse,
            {"verified", "inconclusive", "untestable"},
        ),
        "aligned": (g, lab, ok),
        "offset_0.2s": (inject_offset(g, 0.2), lab, {"warning"}),
        "offset_0.6s": (inject_offset(g, 0.6), lab, {"exclude"}),
        "offset_1s": (inject_offset(g, 1.0), lab, {"exclude"}),
        "offset_13.5s": (inject_offset(g, 13.5), lab, {"exclude"}),
        "cut_1s_mid": (with_cut(g, seconds / 2, 1.0), lab, {"exclude"}),
        "drift_0.03pct": (with_drift(g, 0.0003), lab, {"warning", "verified"}),
        "drift_0.1pct": (with_drift(g, 0.001), lab, {"exclude"}),
        "drift_0.5pct": (with_drift(g, 0.005), lab, {"exclude"}),
        "stray_window": (with_stray_window(g, lab, seconds / 3, 120, -40.0), lab, ok),
        "noisy_windows": (
            with_noisy_windows(
                g, [(seconds * 0.11, seconds * 0.28), (seconds * 0.67, seconds * 0.78)]
            ),
            lab,
            ok | {"inconclusive"},
        ),
        "weak_labels": (simulate_gaze(weak, seed=seed + 100), weak, {"untestable"}),
        "unrelated_labels": (g, other, {"inconclusive", "untestable"}),
        "short_session_aligned": (g[: 236 * FPS], lab[: 236 * FPS], ok),
    }


def a5_verdict(gaze: np.ndarray, labels: np.ndarray) -> str:
    """Original A5a verdict, unchanged, for comparison."""
    return a5.gaze_label_verdict(a5.gaze_label_lags(gaze, labels))["status"]


def power_study(seeds=range(10), seconds: float = 900.0) -> dict:
    """A5 vs A5-R verdict counts per synthetic scenario. Synthetic data only."""
    table: dict = {}
    for seed in seeds:
        for name, (gaze, labels, expected) in scenarios(seconds, seed).items():
            row = table.setdefault(name, {"expected": sorted(expected), "a5": {}, "a5r": {}})
            v1 = a5_verdict(gaze, labels)
            v2 = assess(gaze, labels)["verdict"]["status"]
            row["a5"][v1] = row["a5"].get(v1, 0) + 1
            row["a5r"][v2] = row["a5r"].get(v2, 0) + 1
    for row in table.values():
        n = sum(row["a5r"].values())
        row["a5r_as_expected"] = f"{sum(row['a5r'].get(s, 0) for s in row['expected'])} of {n}"
    return table


# ----------------------------------------------------------------------------------------------
# Real data (only after review)


def audit(data_root: Path, a4_sessions: dict, controls: tuple = NEGATIVE_CONTROLS) -> dict:
    per_session, profiles = {}, {}
    for key, a4_session in a4_sessions.items():
        entry = {"a4_status": a4_session["alignment_status"]}
        if entry["a4_status"] != "verified":
            per_session[key] = entry
            continue
        date, s = key.split("_S")
        annotation = pd.read_csv(
            data_root / f"AudioGazeGBack/{date}_Session_{s}_audio_gaze_gback.csv",
            usecols=[f"P{pc} {kind}" for pc in (1, 2, 3) for kind in ("Gaze", "audio")],
        )
        recordings, coupling = {}, []
        for pc, slot in enumerate(SLOTS, start=1):
            gaze = load_gaze(a5._gaze_path(data_root, date, int(s), slot))
            masked = np.where(causal_validity_mask(gaze)[:, None], gaze, np.nan)
            recordings[slot] = {"a5r": assess(masked, annotation[f"P{pc} Gaze"].to_numpy())}
            wav = data_root / f"Audio/{date}/Session_{s}_{slot}_audio.wav"
            header = read_wav_header(wav)
            energy = log_energy(wav, header["sample_rate"], header["frames"])
            speaking = int((annotation[f"P{pc} audio"] != 0).sum())
            coupling.append(a5.coupling_profile(gaze, energy, speaking))
        profiles[key] = a5._nanmean(coupling)
        per_session[key] = entry | {"recordings": recordings}

    reference = a5.behaviour_reference(profiles, controls)
    for key, profile in profiles.items():
        if reference["informative"]:
            lag = reference["loso_reference_lag_s"][key]
            b = a5.behaviour_verdict(profile, reference["sign"], lag)
        else:
            b = {"status": "uninformative", "lag_s": None, "deviation_s": None}
        per_session[key]["a5b"] = b
        for slot, rec in per_session[key]["recordings"].items():
            rec["a5_exclusion_retained"] = (key, slot) in A5_EXCLUSIONS_RETAINED
            rec["status"] = recording_status(
                "verified",
                rec["a5r"]["verdict"]["status"],
                b["status"],
                rec["a5_exclusion_retained"],
            )
    control = [
        rec["status"]
        for key in controls
        if key in profiles
        for rec in per_session[key]["recordings"].values()
    ]
    discriminates = None if not control else "verified" not in control
    if discriminates is False:
        for key in profiles:
            for rec in per_session[key]["recordings"].values():
                if rec["status"] == "verified":
                    rec["status"] = "inconclusive"
    for key in controls:
        if key in per_session:
            per_session[key]["negative_control"] = True
    return {
        "sessions": per_session,
        "a5b_reference": reference,
        "negative_control": {"sessions": list(controls), "discriminates": discriminates},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", action="store_true", help="run the synthetic study only")
    parser.add_argument(
        "--reviewed-by",
        help="independent reviewer who approved these criteria (needed for real data)",
    )
    args = parser.parse_args(argv)
    from mba_ml.data.verify import METADATA_DIR, data_dir

    verification = METADATA_DIR / "verification"
    if args.synthetic:
        out = verification / "multi_tpc_gaze_alignment_revised_synthetic.json"
        report = {
            "check": "A5-R synthetic power study",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "criteria": criteria(),
            "criteria_sha256": CRITERIA_SHA256,
            "scenarios": power_study(),
        }
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"synthetic study written to {out}")
        return
    if not args.reviewed_by:
        raise SystemExit(
            "A5-R criteria are a post-hoc proposal pending independent review. "
            "Pass --reviewed-by NAME once review is recorded in GAZE_AUDIO_ALIGNMENT_REVISED.md."
        )
    a4 = json.loads((verification / "multi_tpc_audio_alignment.json").read_text(encoding="utf-8"))
    report = {
        "dataset": "multi_tpc",
        "check": "A5-R gaze-to-audio alignment (revised, post hoc)",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "reviewed_by": args.reviewed_by,
        "criteria": criteria(),
        "criteria_sha256": CRITERIA_SHA256,
        **audit(data_dir() / DATA_SUBDIR, a4["sessions"]),
    }
    out = verification / "multi_tpc_gaze_alignment_revised.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"criteria {CRITERIA_SHA256[:12]}  written to {out}")


if __name__ == "__main__":
    main()
