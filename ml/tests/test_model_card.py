"""Model card generation (mba_ml.inference.model_card): validation, rendering, no overwrite.

Evaluated records are synthetic, in a temporary copy of the registry, registered through the real
registration path from a synthetic LOPO run (random weights, made-up errors; not results). The
unevaluated skeleton comes from `fixtures/registry_skeleton/` (the v1 skeleton as committed in
4ce317b, before the real registration). The real registry is only read. Nothing is activated.
"""

import copy
import hashlib
import importlib.util
import json
import math
import re
import shutil
from pathlib import Path

import pytest

from mba_ml.inference import model_card as mc
from mba_ml.inference.registry import (
    GAZE,
    NOT_EVALUATED,
    REGISTRY_DIR,
    ModelRegistry,
    model_card_problems,
)

_spec = importlib.util.spec_from_file_location(
    "registry_test_helpers", Path(__file__).with_name("test_model_registry.py")
)
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
SKELETON = _h.SKELETON_DIR / GAZE / "v1"


def _digest(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file()}  # fmt: skip


@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    """A temporary registry with one synthetic evaluated version (never activated)."""
    before = _digest(REGISTRY_DIR)
    tmp = tmp_path_factory.mktemp("card")
    root = tmp / "registry"
    shutil.copytree(_h.SKELETON_DIR, root)
    registry = ModelRegistry(root)
    run_dir, ckpt, crops = _h.fake_run(tmp)
    info = _h.register(registry, run_dir, ckpt, crops)
    yield {"registry": registry, "info": info, "tmp": tmp,
           "doc": json.loads((info.path / "metrics.json").read_text())}  # fmt: skip
    assert registry.active() == {}
    assert _digest(REGISTRY_DIR) == before  # the real registry was only read


def results_of(card: str) -> str:
    return card.split("## 5. Results")[1].split("## 6.")[0]


# ------------------------------------------------------------------ valid metrics


def test_card_from_valid_metrics_is_complete_and_numbers_come_from_metrics(registered, tmp_path):
    info, doc = registered["info"], registered["doc"]
    assert mc.validate_metrics(doc) == []
    out = tmp_path / "card.md"
    assert mc.write_card(info.path, out) == {"status": "evaluated", "output": str(out),
                                             "unchanged_template": False}  # fmt: skip
    card = out.read_text()
    assert not any(p in card for p in ("NOT EVALUATED", "not yet evaluated"))
    assert doc["weights"]["sha256"] in card and doc["evaluation"]["config_sha256"] in card
    m = doc["metrics"]
    head = m["model"]["across_participants"]
    assert f"{head['mean']:.2f} ± {head['sd']:.2f}" in results_of(card)
    sec = m["secondary"]["model"]
    assert f"{sec['pitch_mae_deg']['across_participants']['mean']:.2f}" in results_of(card)
    rows = re.findall(r"^\| p\d\d \| ([\d.]+) \| ([\d.]+) \|$", card, re.M)
    assert len(rows) == 15  # every held-out participant, sorted, from per_participant
    for (model, base), p in zip(rows, sorted(m["model"]["per_participant"]), strict=True):
        assert model == f"{m['model']['per_participant'][p]:.2f}"
        assert base == f"{m['baseline_training_mean_gaze']['per_participant'][p]:.2f}"
    assert "none in the test folds" in card  # the synthetic run has no flagged images
    # sections other than the replaced ones are kept verbatim
    template = (info.path / "MODEL_CARD.md").read_text()
    for section in ("## 2. Intended use", "## 6. Limitations and risks", "## 7. Citation"):
        part = template.split(section)[1].split("\n## ")[0]
        assert part in card


def test_rendering_is_deterministic_and_passes_the_activation_card_check(registered, tmp_path):
    info, doc = registered["info"], registered["doc"]
    template = (info.path / "MODEL_CARD.md").read_text()
    first = mc.render_card(template, copy.deepcopy(doc))
    assert first == mc.render_card(template, copy.deepcopy(doc))
    # check the card the way set_active would, on a copy of the version (never activated)
    trial = tmp_path / "v1"
    shutil.copytree(info.path, trial)
    (trial / "MODEL_CARD.md").write_text(first)
    assert model_card_problems(type(info)(**{**info.__dict__, "path": trial})) == []
    assert registered["registry"].active() == {}


def test_missing_secondary_metrics_are_stated_not_invented(registered):
    doc = copy.deepcopy(registered["doc"])
    del doc["metrics"]["secondary"]
    doc["metrics"]["model_median"] = None
    card = mc.render_card((registered["info"].path / "MODEL_CARD.md").read_text(), doc)
    results = results_of(card)
    assert results.count(mc.NOT_RECORDED) == 5  # median (2), pitch/yaw (2), flagged (1)


# ------------------------------------------------------------------ unevaluated


def test_the_unevaluated_skeleton_keeps_its_placeholders(tmp_path):
    doc = json.loads((SKELETON / "metrics.json").read_text())
    template = (SKELETON / "MODEL_CARD.md").read_text()
    assert doc["status"] == NOT_EVALUATED and mc.validate_metrics(doc) == []
    assert mc.render_card(template, doc) == template  # no number is generated
    out = tmp_path / "card.md"
    assert mc.write_card(SKELETON, out)["unchanged_template"] is True
    results = results_of(out.read_text())
    assert "Not yet evaluated" in results
    assert not any(ch.isdigit() for ch in results.replace("V4", "").replace("V6b", ""))


def test_unevaluated_with_numbers_is_rejected():
    doc = json.loads((SKELETON / "metrics.json").read_text())
    doc["metrics"] = {"model": {"across_participants": {"mean": 3.0, "sd": 1.0}}}
    assert mc.validate_metrics(doc) == ["not_evaluated but 'metrics' is not null"]
    with pytest.raises(mc.ModelCardError, match="not_evaluated"):
        mc.render_card((SKELETON / "MODEL_CARD.md").read_text(), doc)


# ------------------------------------------------------------ missing, malformed, inconsistent


def _broken(doc, change):
    d = copy.deepcopy(doc)
    change(d)
    return mc.validate_metrics(d)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: d.update(metrics=None), "'metrics' is missing"),
        (lambda d: d["metrics"].pop("model"), "metrics.model: missing"),
        (lambda d: d["metrics"]["model"].pop("per_participant"), "per_participant: missing"),
        (lambda d: d.update(weights=None), "'weights' is missing"),
        (lambda d: d["evaluation"].pop("run_id"), "evaluation.run_id: missing"),
        (lambda d: d.pop("registration_checks"), "registration_checks: missing"),
        (lambda d: d.pop("registered"), "registered: missing"),
    ],
)  # fmt: skip
def test_missing_fields_are_reported(registered, change, problem):
    problems = _broken(registered["doc"], change)
    assert any(problem in p for p in problems), problems


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: d["metrics"]["model"]["per_participant"].update(p00=math.nan), "non-finite"),
        (lambda d: d["metrics"]["model"]["per_participant"].update(p00=-1.0), "negative"),
        (lambda d: d["metrics"]["model"]["per_participant"].update(p00="5"), "non-finite"),
        (lambda d: d["metrics"]["model"]["across_participants"].update(sd=None), "finite numbers"),
        (lambda d: d["weights"].update(sha256="abc"), "not a SHA-256"),
        (lambda d: d.update(status="trained"), "unknown status"),
        (lambda d: d["evaluation"].update(runs="45"), "positive integer"),
    ],
)  # fmt: skip
def test_malformed_values_are_reported(registered, change, problem):
    problems = _broken(registered["doc"], change)
    assert any(problem in p for p in problems), problems


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda d: d["metrics"]["model"]["across_participants"].update(mean=1.0),
         "does not follow from per_participant"),
        (lambda d: d["metrics"]["baseline_training_mean_gaze"]["per_participant"].pop("p03"),
         "participants differ"),
        (lambda d: d["metrics"]["model"]["across_participants"].update(n=14), "n = 14"),
        (lambda d: d["evaluation"].update(runs=44), "not a whole number of runs"),
        (lambda d: d["registration_checks"][0].update(ok=False), "not every check passed"),
        (lambda d: d["metrics"]["secondary"]["model"]["yaw_mae_deg"]["across_participants"]
         .update(mean=0.0), "secondary.model.yaw_mae_deg"),
    ],
)  # fmt: skip
def test_inconsistent_metrics_are_reported(registered, change, problem):
    problems = _broken(registered["doc"], change)
    assert any(problem in p for p in problems), problems


def test_no_card_is_rendered_from_invalid_metrics(registered, tmp_path):
    doc = copy.deepcopy(registered["doc"])
    doc["metrics"]["model"]["across_participants"]["mean"] = 1.0
    with pytest.raises(mc.ModelCardError, match="cannot back a model card"):
        mc.render_card((registered["info"].path / "MODEL_CARD.md").read_text(), doc)
    assert mc.validate_metrics("not json object") == ["metrics.json is not a JSON object"]


# ------------------------------------------------------------------ files and template


def test_never_overwrites_an_existing_file(registered, tmp_path):
    info = registered["info"]
    card_before = (info.path / "MODEL_CARD.md").read_bytes()
    with pytest.raises(mc.ModelCardError, match="never overwrites"):
        mc.write_card(info.path, info.path / "MODEL_CARD.md")  # the registry record itself
    assert (info.path / "MODEL_CARD.md").read_bytes() == card_before
    existing = tmp_path / "card.md"
    existing.write_text("keep me")
    with pytest.raises(mc.ModelCardError):
        mc.write_card(info.path, existing)
    assert existing.read_text() == "keep me"


def test_a_template_without_the_expected_parts_is_refused(registered):
    template = (registered["info"].path / "MODEL_CARD.md").read_text()
    with pytest.raises(mc.ModelCardError, match="section 5"):
        mc.render_card(template.replace("## 5. Results", "## 5. Findings"), registered["doc"])
    doubled = template + "\n| Deployed weights | again |\n"
    with pytest.raises(mc.ModelCardError, match="Deployed weights"):
        mc.render_card(doubled, registered["doc"])


def test_cli_check_and_write(registered, tmp_path, capsys):
    before = _digest(REGISTRY_DIR)
    assert mc.main(["--version-dir", str(SKELETON), "--check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": NOT_EVALUATED, "problems": []}
    out = tmp_path / "card.md"
    assert mc.main(["--version-dir", str(registered["info"].path), "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "evaluated" and out.is_file()
    assert mc.main(["--version-dir", str(registered["info"].path), "--output", str(out)]) == 1
    assert "never overwrites" in capsys.readouterr().err
    bad = tmp_path / "bad"
    shutil.copytree(registered["info"].path, bad)
    doc = json.loads((bad / "metrics.json").read_text())
    doc["weights"]["sha256"] = "x"
    (bad / "metrics.json").write_text(json.dumps(doc))
    assert mc.main(["--version-dir", str(bad), "--check"]) == 1
    assert mc.main(["--version-dir", str(tmp_path / "missing"), "--check"]) == 2
    assert _digest(REGISTRY_DIR) == before
