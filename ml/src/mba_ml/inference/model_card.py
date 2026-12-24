"""Model card generation from a registered version's metrics.json (Phase 4, Task 6).

Numbers in a model card are never typed by hand (MODEL_CARD.md, GAZE_MODEL_REGISTRATION.md §4).
This module validates a version's `metrics.json` and renders its card from the committed card
template (the version's own MODEL_CARD.md):

- `validate_metrics(doc)` lists every problem: missing or malformed fields, non-finite or
  negative errors, a headline mean ± SD that does not follow from the per-participant values,
  participant or run counts that disagree, a weights hash that is not SHA-256, failed
  registration checks. An evaluated card is rendered only when this list is empty.
- A `not_evaluated` version must have null metrics, evaluation and weights; its card is the
  template, unchanged: the "not yet evaluated" placeholders stay and no number is produced.
- `render_card(template, doc)` replaces exactly these parts of the template, each of which must
  occur once: the status note, the training-status note (if present), the "Config hash, code
  commit" and "Deployed weights" rows, section 5 (Results), and one new version-history row.
  Everything else (intended use, data, limitations, citations) is kept verbatim. The output
  depends only on its inputs (no clock, sorted participants, fixed number formats).
- `write_card(version_dir, output)` never writes into an existing file, so it cannot overwrite
  a registry record; replacing the registry's MODEL_CARD.md with the output is a separate,
  reviewed step, after which `ModelRegistry.set_active` checks the card again.

Command line (writes only the --output file, which must not exist):
    python -m mba_ml.inference.model_card --version-dir model_registry/gaze_estimator/v1 \
        [--output card.md] [--check]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from mba_ml.evaluation.gaze_metrics import mean_sd
from mba_ml.inference.registry import CARD_PLACEHOLDERS, EVALUATED, NOT_EVALUATED

GENERATOR = "mba_ml.inference.model_card"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
UNIT = "°"
NOT_RECORDED = "not recorded in metrics.json"
HEADLINE_TOL = 1e-6  # relative tolerance when recomputing mean ± SD from per-participant values

STATUS_NOTE = re.compile(r"^> \*\*Status: NOT EVALUATED\.\*\*.*$", re.M)
TRAINING_NOTE = re.compile(r"^> \*\*Training status.*$", re.M)
CONFIG_ROW = re.compile(r"^\| Config hash, code commit \|.*\|$", re.M)
WEIGHTS_ROW = re.compile(r"^\| Deployed weights \|.*\|$", re.M)
RESULTS = re.compile(r"^## 5\. Results\n.*?(?=^## 6\. )", re.M | re.S)
HISTORY = re.compile(
    r"^## 8\. Version history\n\n\| Date \| Change \|\n\|---\|---\|\n(?:\|.*\|\n)*", re.M
)


class ModelCardError(ValueError):
    """The metrics cannot support a card, or the template does not have the expected parts."""


# ----------------------------------------------------------------------------------------------
# Validation


def _number(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _check_aggregate(agg, name: str, problems: list[str], participants: set | None) -> set | None:
    """An aggregate_lopo result: finite non-negative per-participant errors whose mean ± SD equal
    across_participants. Returns its participant set."""
    if not isinstance(agg, dict):
        problems.append(f"{name}: missing or not an object")
        return None
    per = agg.get("per_participant")
    across = agg.get("across_participants")
    if not isinstance(per, dict) or not per:
        problems.append(f"{name}.per_participant: missing or empty")
        return None
    bad = sorted(p for p, v in per.items() if not _number(v) or v < 0)
    if bad:
        problems.append(f"{name}.per_participant: non-finite or negative values for {bad}")
        return set(per)
    if not isinstance(across, dict) or not all(_number(across.get(k)) for k in ("mean", "sd")):
        problems.append(f"{name}.across_participants: mean and sd must be finite numbers")
        return set(per)
    expected = mean_sd(list(per.values()))
    for k in ("mean", "sd"):
        if not math.isclose(across[k], expected[k], rel_tol=HEADLINE_TOL, abs_tol=1e-9):
            problems.append(f"{name}.across_participants.{k} = {across[k]} does not follow from "
                            f"per_participant ({expected[k]})")  # fmt: skip
    if across.get("n") not in (None, len(per)):
        problems.append(f"{name}.across_participants.n = {across.get('n')} but "
                        f"{len(per)} participants")  # fmt: skip
    if participants is not None and set(per) != participants:
        problems.append(f"{name}: participants differ from the headline's")
    return set(per)


def validate_metrics(doc) -> list[str]:
    """Every reason the document cannot back a model card (empty list: it can)."""
    if not isinstance(doc, dict):
        return ["metrics.json is not a JSON object"]
    status = doc.get("status")
    if status == NOT_EVALUATED:
        return [f"not_evaluated but '{k}' is not null" for k in ("metrics", "evaluation", "weights")
                if doc.get(k) is not None]  # fmt: skip
    if status != EVALUATED:
        return [f"unknown status {status!r}"]
    problems: list[str] = []
    m, ev, w = doc.get("metrics"), doc.get("evaluation"), doc.get("weights")
    if not isinstance(m, dict):
        return ["evaluated but 'metrics' is missing"]
    if not isinstance(ev, dict):
        problems.append("evaluated but 'evaluation' is missing")
        ev = {}
    if not isinstance(w, dict):
        problems.append("evaluated but 'weights' is missing")
        w = {}

    people = _check_aggregate(m.get("model"), "metrics.model", problems, None)
    _check_aggregate(m.get("baseline_training_mean_gaze"), "metrics.baseline_training_mean_gaze",
                     problems, people)  # fmt: skip
    if m.get("model_median") is not None:
        _check_aggregate(m["model_median"], "metrics.model_median", problems, people)
    sec = m.get("secondary")
    if sec is not None:
        for side in ("model", "baseline"):
            for key, agg in ((sec.get(side) or {}) if isinstance(sec, dict) else {}).items():
                _check_aggregate(agg, f"metrics.secondary.{side}.{key}", problems, people)
        if isinstance(sec, dict) and sec.get("flagged_images") is not None:
            flagged = _check_aggregate(sec["flagged_images"], "metrics.secondary.flagged_images",
                                       problems, None)  # fmt: skip
            if flagged and people and not flagged <= people:
                problems.append("metrics.secondary.flagged_images: participants outside the run")

    runs = ev.get("runs")
    if not isinstance(runs, int) or runs < 1:
        problems.append("evaluation.runs: missing or not a positive integer")
    elif people and runs % len(people):
        problems.append(f"evaluation.runs = {runs} is not a whole number of runs per participant "
                        f"({len(people)} participants)")  # fmt: skip
    for key in ("run_id", "config_sha256"):
        if not ev.get(key):
            problems.append(f"evaluation.{key}: missing")
    if not (ev.get("code") or {}).get("commit"):
        problems.append("evaluation.code.commit: missing")

    if not SHA256.match(str(w.get("sha256", ""))):
        problems.append("weights.sha256: not a SHA-256 hex digest")
    if not w.get("selection"):
        problems.append("weights.selection: missing (the deployed-weights decision)")
    if not str(w.get("description", "")).strip():
        problems.append("weights.description: missing")

    checks = doc.get("registration_checks")
    if not isinstance(checks, list) or not checks:
        problems.append("registration_checks: missing")
    elif not all(isinstance(c, dict) and c.get("ok") is True for c in checks):
        problems.append("registration_checks: not every check passed")
    if not doc.get("registered"):
        problems.append("registered: missing (registration date)")
    return problems


# ----------------------------------------------------------------------------------------------
# Rendering


def _deg(x: float) -> str:
    return f"{x:.2f}"


def _mean_sd(agg: dict | None) -> str:
    if not agg:
        return NOT_RECORDED
    a = agg["across_participants"]
    sd = "n/a" if not _number(a.get("sd")) else _deg(a["sd"])
    return f"{_deg(a['mean'])} ± {sd}"


def _replace_once(pattern: re.Pattern, text: str, new: str, what: str) -> str:
    found = pattern.findall(text)
    if len(found) != 1:
        raise ModelCardError(f"template: expected exactly one {what}, found {len(found)}")
    return pattern.sub(lambda _: new, text, count=1)


def results_section(doc: dict) -> str:
    m, ev = doc["metrics"], doc["evaluation"]
    sec = m.get("secondary") or {}
    model, base = m["model"], m["baseline_training_mean_gaze"]
    people = sorted(model["per_participant"])
    seeds = ev["runs"] // len(people)
    sm, sb = sec.get("model") or {}, sec.get("baseline") or {}
    median_model = sm.get("median_angular_error_deg") or m.get("model_median")

    def axes(side: dict) -> str:
        if not (side.get("pitch_mae_deg") and side.get("yaw_mae_deg")):
            return NOT_RECORDED
        return f"{_mean_sd(side['pitch_mae_deg'])} / {_mean_sd(side['yaw_mae_deg'])}"

    flagged = sec.get("flagged_images")
    flagged_text = (
        f"{_mean_sd(flagged)} ({len(flagged['per_participant'])} participants)"
        if flagged else ("none in the test folds" if "flagged_images" in sec else NOT_RECORDED)
    )  # fmt: skip
    lines = [
        "## 5. Results",
        "",
        f"Generated by `{GENERATOR}` from `metrics.json`; do not edit these numbers by hand. "
        f"LOPO run `{ev['run_id']}`: {ev['runs']} runs ({len(people)} held-out participants × "
        f"{seeds} seeds). Errors in degrees ({UNIT}); mean ± SD across participants of each "
        "participant's seed-averaged error (MODEL_EVALUATION_PLAN.md §4).",
        "",
        "| Metric | Model | Baseline (mean training gaze) |",
        "|---|---|---|",
        f"| Mean angular error, mean ± SD across participants ({UNIT}) | {_mean_sd(model)} | "
        f"{_mean_sd(base)} |",
        f"| Median angular error, mean ± SD across participants ({UNIT}) | "
        f"{_mean_sd(median_model)} | {_mean_sd(sb.get('median_angular_error_deg'))} |",
        f"| Pitch MAE / yaw MAE, mean ± SD across participants ({UNIT}) | {axes(sm)} | "
        f"{axes(sb)} |",
        f"| Flagged images (V4, V6b), mean angular error ({UNIT}) | {flagged_text} | — |",
        "",
        f"Per-participant mean angular error ({UNIT}, mean over seeds):",
        "",
        "| Participant | Model | Baseline |",
        "|---|---|---|",
        *[
            f"| {p} | {_deg(model['per_participant'][p])} | {_deg(base['per_participant'][p])} |"
            for p in people
        ],  # fmt: skip
        "",
        "These figures are leave-one-participant-out results on MPIIFaceGaze. They do not measure "
        "accuracy on webcam input (§2, §6).",
        "",
        "",
    ]
    return "\n".join(lines)


def render_card(template: str, doc: dict) -> str:
    """The card for `doc`. A not_evaluated document returns the template unchanged."""
    problems = validate_metrics(doc)
    if problems:
        raise ModelCardError("metrics.json cannot back a model card: " + "; ".join(problems))
    if doc["status"] == NOT_EVALUATED:
        return template
    ev, w = doc["evaluation"], doc["weights"]
    registered = str(doc["registered"])
    date = registered[:10]
    code = ev.get("code") or {}
    text = _replace_once(STATUS_NOTE, template,
                         f"> **Status: EVALUATED** (registered {registered}). The numbers in this "
                         f"card are generated from `metrics.json` by `{GENERATOR}`.",
                         "status note")  # fmt: skip
    if TRAINING_NOTE.search(text):
        text = _replace_once(TRAINING_NOTE, text,
                             f"> **Evaluation:** LOPO run `{ev['run_id']}` ({ev['runs']} runs), "
                             "registered after every check in GAZE_MODEL_REGISTRATION.md passed "
                             f"({len(doc['registration_checks'])} checks).",
                             "training-status note")  # fmt: skip
    text = _replace_once(CONFIG_ROW, text,
                         f"| Config hash, code commit | `{ev['config_sha256']}`, "
                         f"`{code.get('commit')}` (uncommitted changes: {code.get('dirty')}) |",
                         "'Config hash, code commit' row")  # fmt: skip
    where = f", fold {w['fold']}, seed {w['seed']}" if w.get("fold") is not None else ""
    description = w["description"].strip()
    description += "" if description.endswith((".", "!", "?")) else "."
    text = _replace_once(WEIGHTS_ROW, text,
                         f"| Deployed weights | `{w['selection']}`{where}: "
                         f"{w.get('meaning', '').strip()}. {description} "
                         f"File `{w.get('file', 'model.pt')}`, SHA-256 `{w['sha256']}`. |",
                         "'Deployed weights' row")  # fmt: skip
    text = _replace_once(RESULTS, text, results_section(doc), "section 5 (Results)")
    history = HISTORY.search(text)
    if not history:
        raise ModelCardError("template: section 8 (Version history) table not found")
    row = (f"| {date} | Registered from LOPO run `{ev['run_id']}`; card generated from "
           f"metrics.json by `{GENERATOR}`. |\n")  # fmt: skip
    text = text[: history.end()] + row + text[history.end() :]
    left = [p for p in CARD_PLACEHOLDERS if p in text]
    if left:
        raise ModelCardError(f"template: placeholders left after rendering: {left}")
    return text


def write_card(version_dir: Path, output: Path) -> dict:
    """Render the card of `version_dir` into `output`, which must not exist."""
    version_dir, output = Path(version_dir), Path(output)
    if output.exists():
        raise ModelCardError(f"{output} exists; the generator never overwrites a file")
    doc = json.loads((version_dir / "metrics.json").read_text(encoding="utf-8"))
    template = (version_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
    card = render_card(template, doc)
    output.write_text(card, encoding="utf-8")
    return {"status": doc["status"], "output": str(output), "unchanged_template": card == template}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a model card from metrics.json")
    parser.add_argument("--version-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="new file to write (never overwritten)")
    parser.add_argument("--check", action="store_true", help="only validate metrics.json")
    args = parser.parse_args(argv)
    try:
        doc = json.loads((args.version_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    problems = validate_metrics(doc)
    if args.check or not args.output:
        print(json.dumps({"status": doc.get("status") if isinstance(doc, dict) else None,
                          "problems": problems}, indent=1))  # fmt: skip
        return 0 if not problems else 1
    try:
        print(json.dumps(write_card(args.version_dir, args.output), indent=1))
    except ModelCardError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
