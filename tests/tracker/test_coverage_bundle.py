"""Only independent failures may survive a damaged coverage artifact."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tests.tracker.test_coverage_revisions import (
    HEAD,
    MATRIX,
    History,
    applied,
    changed,
)
from tools.coverage import report
from tools.tracker import __main__ as cli
from tools.tracker import artifacts, coverage_bundle, engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage


def _pair(source, target, feature):
    row = backend_row(source, "input", [feature])
    return {key: row[key] for key in ("features", "counts", "score")} | {
        "source": source,
        "target": target,
    }


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setattr(coverage.pairs, "keys", lambda rows: {})
    checked = feature_entry("clip-distance", "supported")
    wrong = feature_entry("clip-distance", "wrong", detail="TypeError: bad arity")
    untested = feature_entry("cos", "untested", detail="dxc is not installed")
    data = coverage_report(
        backend_row("glsl", "input", [checked]),
        backend_row("slang", "output", [checked]),
        backend_row("hlsl", "input", [untested]),
        backend_row("cuda", "input", [checked]),
        backend_row("gles", "output", [checked]),
    ) | {
        "schema": report.SCHEMA,
        "commit": HEAD,
        "matrix": {"commit": MATRIX},
        "pairs": [_pair("glsl", "slang", wrong), _pair("cuda", "gles", checked)],
    }
    folder = tmp_path / "coverage"
    for name, value in report.site(data).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    coverage_bundle.collect(tmp_path)
    return SimpleNamespace(
        root=folder,
        coverage=folder / "coverage.json",
        coverage_inputs=tmp_path / "coverage-inputs.json",
        allow_partial=True,
        repository="o/r",
        matrix_replay=None,
        corpus=None,
        conformance=None,
        demo=None,
        fuzz=None,
        runs=False,
    )


def _scans(args):
    return cli._scans(args, History({MATRIX: changed(MATRIX, "crosstl/core.py")}))


def _plan(scans, known=()):
    actions, waiting = engine.plan(scans, known)
    assert not waiting
    return actions


@pytest.mark.parametrize("filename", ["cuda-input.json", "pairs/cuda-to-gles.json"])
@pytest.mark.parametrize("missing", [True, False])
def test_unrelated_broken_file_keeps_only_verified_new_failures(
    bundle, filename, missing, capsys
):
    original = _scans(bundle)
    fresh = _plan(original)
    path = bundle.root / "features" / filename
    if missing:
        path.unlink()
    else:
        path.write_text("{")
    scans = _scans(bundle)
    actions = _plan(scans)
    assert len(actions) == 2
    assert all(s.create_only for s in scans)
    assert all(a.kind == "create" and a in fresh for a in actions)
    assert any(a.key == "probe/hlsl/validator" for a in actions)
    (wrong,) = (a for a in actions if a.key.startswith("matrix/slang/"))
    assert items_of(wrong.body) == {"glsl/slang/clip-distance"}
    assert "TypeError: bad arity" in wrong.body and MATRIX in wrong.body
    assert filename in capsys.readouterr().out
    known = applied(fresh)
    assert not _plan(scans, known)
    assert not _plan(scans, [replace(i, body=i.body + "\nActive") for i in known])
    assert not _plan(
        scans, [replace(i, state="closed", reason="completed") for i in known]
    )
    bundle.allow_partial = False
    with pytest.raises((ValueError, OSError)):
        _scans(bundle)


def test_healthy_and_legacy_inputs_have_identical_actions(bundle):
    receipts = _scans(bundle)
    bundle.coverage_inputs = None
    original = _scans(bundle)
    assert receipts == original
    assert _plan(receipts) == _plan(original)
    assert any(not source.create_only for source in receipts)
    (bundle.root / "features/cuda-input.json").unlink()
    assert not _scans(bundle)


@pytest.mark.parametrize("name", ["GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA"])
def test_unrelated_runs_cannot_supply_any_evidence(bundle, monkeypatch, name):
    monkeypatch.setenv(name, "4" * 40 if name == "GITHUB_SHA" else "9")
    assert not _scans(bundle)


@pytest.mark.parametrize("side", ["glsl-input", "slang-output"])
def test_missing_direct_owner_cannot_create_a_duplicate_pair_report(
    bundle, monkeypatch, side
):
    monkeypatch.setattr(
        coverage.pairs,
        "keys",
        lambda rows: {
            (language, "function", "clip-distance"): "same"
            for language in ("glsl", "slang")
        },
    )
    index = json.loads(bundle.coverage.read_bytes())
    filename = f"features/{side}.json"
    path = bundle.root / filename
    # The same diagnostic belongs to a direct row under a complete publication.
    direct = json.loads(path.read_bytes())
    pair = json.loads((bundle.root / "features/pairs/glsl-to-slang.json").read_bytes())
    direct.update({key: pair[key] for key in ("columns", "details", "features")})
    path.write_text(json.dumps(direct))
    entry = next(row for row in index["backends"] if row["file"] == filename)
    entry.update(counts=index["pairs"][0]["counts"], score=0.0)
    bundle.coverage.write_text(json.dumps(index))
    coverage_bundle.collect(bundle.root.parent)
    assert not any(a.key.startswith("matrix/slang/") for a in _plan(_scans(bundle)))
    path.unlink()
    (independent,) = _plan(_scans(bundle))
    assert independent.key == "probe/hlsl/validator"


@pytest.mark.parametrize(
    "defect",
    ["index", "receipt", "owner", "repeated", "path", "stamp", "unlisted", "orphan"],
)
def test_untrusted_inventory_never_selects_individual_results(bundle, defect):
    if defect == "receipt":
        bundle.coverage_inputs.write_text("{}")
    elif defect == "index":
        bundle.coverage.write_text(bundle.coverage.read_text() + "\n")
    else:
        data = json.loads(bundle.coverage.read_bytes())
        if defect == "owner":
            data["pairs"][1]["target"] = "rust"
        elif defect == "repeated":
            data["pairs"].append(data["pairs"][1])
        elif defect == "unlisted":
            data["pairs"].pop()
        elif defect == "orphan":
            removed = data["backends"].pop(0)
            (bundle.root / removed["file"]).unlink()
        elif defect == "stamp":
            data["matrix"]["commit"] = "not a revision"
        else:
            data["backends"][0]["file"] = "../outside.json"
        bundle.coverage.write_text(json.dumps(data))
        coverage_bundle.collect(bundle.root.parent)
    assert not _scans(bundle)


@pytest.mark.parametrize(
    "damage",
    [
        "swapped",
        "foreign",
        "truncated",
        "totals",
        "column",
        "unknown",
        "identity",
        "bad_detail",
        "non_string",
        "invalid_message",
        "score",
    ],
)
def test_bad_result_cannot_invent_a_new_failure_or_close_a_previous_one(bundle, damage):
    known = applied(_plan(_scans(bundle)))
    file = bundle.root / "features/pairs/glsl-to-slang.json"
    body = json.loads(file.read_bytes())
    if damage == "swapped":
        body["details"][0] = "An unrelated error from a different run"
    elif damage == "foreign":
        body["target"] = "gles"
    elif damage == "truncated":
        body["features"][0].pop()
    elif damage == "totals":
        body["features"].clear()
    elif damage == "column":
        body["columns"][-1] = "name"
    elif damage == "score":
        index = json.loads(bundle.coverage.read_bytes())
        index["pairs"][0]["score"] = 100.0
        bundle.coverage.write_text(json.dumps(index))
    elif damage == "invalid_message":
        body["details"][0] = {"unexpected": "data"}
    elif damage == "bad_detail":
        body["features"][0][body["columns"].index("detail")] = -1
    elif damage == "non_string":
        body["features"][0][body["columns"].index("name")] = ["clip-distance"]
    elif damage == "identity":
        body["features"][0][0] = None
    else:
        body["features"][0][body["columns"].index("outcome")] = "unknown"
    file.write_text(json.dumps(body))
    if damage != "swapped":
        coverage_bundle.collect(bundle.root.parent)
    sources = _scans(bundle)
    (action,) = _plan(sources)
    assert action.key == "probe/hlsl/validator"
    assert not _plan(sources, known)


def test_missing_collector_file_cannot_be_filled_with_another_run(bundle):
    path = bundle.root / "features/pairs/glsl-to-slang.json"
    data = path.read_bytes()
    path.unlink()
    coverage_bundle.collect(bundle.root.parent)
    path.write_bytes(data)
    (action,) = _plan(_scans(bundle))
    assert action.key == "probe/hlsl/validator"


def test_link_leading_outside_the_artifact_is_not_evidence(bundle):
    path = bundle.root / "features/pairs/glsl-to-slang.json"
    outside = bundle.root.parent / "elsewhere.json"
    path.rename(outside)
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks is unavailable here")
    (other,) = _plan(_scans(bundle))
    assert other.key == "probe/hlsl/validator"


def test_loader_preserves_original_tool_and_runtime_outcomes_during_partial_reads(
    bundle,
):
    # An actual runtime timeout after the reference passed is its own diagnosis.
    file = bundle.root / "features/glsl-input.json"
    raw = json.loads(file.read_bytes())
    raw["columns"].append("runtime_failures")
    raw["features"][0].append({"vulkan-lavapipe": "timeout"})
    file.write_text(json.dumps(raw))
    index = json.loads(bundle.coverage.read_bytes())
    index["backends"][0].update(executes=True, executed=0)
    bundle.coverage.write_text(json.dumps(index))
    coverage_bundle.collect(bundle.root.parent)
    controls = _plan(_scans(bundle))
    (bundle.root / "features/pairs/cuda-to-gles.json").write_text("{")
    partial = _plan(_scans(bundle))
    assert all(a in controls for a in partial)
    assert {a.key.split("/")[0] for a in partial} == {"probe", "runtime", "matrix"}
    (timeout,) = (a for a in partial if a.key.startswith("runtime/"))
    assert timeout.key == "runtime/row/glsl/input/vulkan-lavapipe"
    assert "timeout" in timeout.body


def test_unrelated_partial_download_cannot_close_any_current_issue(bundle):
    scans = _scans(bundle)
    existing = applied(_plan(scans))
    # Restore the validator on this checkout, leaving the checked program unchanged.
    feature = feature_entry("cos", "supported")
    row = backend_row("hlsl", "input", [feature])
    files = report.site(coverage_report(row))
    path = bundle.root / "features/hlsl-input.json"
    path.write_text(files["features/hlsl-input.json"])
    index = json.loads(bundle.coverage.read_bytes())
    old = next(b for b in index["backends"] if b["file"] == "features/hlsl-input.json")
    old.update(validator="dxc", score=100.0, counts=row["counts"])
    bundle.coverage.write_text(json.dumps(index))
    coverage_bundle.collect(bundle.root.parent)
    (action,) = _plan(_scans(bundle), existing)
    assert (action.kind, action.key) == ("close", "probe/hlsl/validator")
    (bundle.root / "features/cuda-input.json").unlink()
    repeated = existing + [
        replace(i, number=i.number + 100, id=i.id + 100) for i in existing
    ]
    assert not _plan(_scans(bundle), repeated)


def test_read_only_collector_passes_the_receipt_to_the_issue_writer(
    bundle, monkeypatch
):
    bundle.coverage_inputs.unlink()
    calls = []
    monkeypatch.setattr(artifacts, "newest", lambda source, *_: calls.append(source))
    artifacts.collect(bundle.root.parent, None)
    assert calls == list(artifacts.SOURCES)
    receipt = json.loads(bundle.coverage_inputs.read_bytes())
    assert receipt["run"] == ["123", "2", HEAD]
    assert len(receipt["files"]) == 7
    actions = Path(".github/actions/track-issues/action.yml")
    command = yaml.safe_load(actions.read_text())["runs"]["steps"][-1]["run"]
    assert '--coverage-inputs "$measured/coverage-inputs.json"' in command
    seen = []
    monkeypatch.setattr(cli, "_file", seen.append)
    cli.main(
        [
            "--repository",
            bundle.repository,
            "file",
            "--allow-partial",
            "--coverage",
            str(bundle.coverage),
            "--coverage-inputs",
            str(bundle.coverage_inputs),
        ]
    )
    assert _plan(_scans(seen[0])) == _plan(_scans(bundle))
