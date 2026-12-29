"""An older rejection applies to one generated shader. A changed hash cannot prove a fix."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.conformance.fuzz import worker
from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tests.tracker.test_coverage_revisions import (
    HEAD,
    MATRIX,
    History,
    applied,
    changed,
)
from tools.coverage import pairs, report
from tools.tracker import __main__ as cli
from tools.tracker import engine, replay_coverage
from tools.tracker.model import items_of

OLD = "1" * 64
NEW = "2" * 64


def rejected(name, digest=OLD):
    return feature_entry(
        name, "wrong", detail="probe.metal:12:38: error: illegal cast"
    ) | {"rejected": {"source": name, "suffix": ".wgsl", "sha256": digest}}


def measurement(*features):
    cell = backend_row("wgsl", "output", features)
    return coverage_report() | {
        "commit": HEAD,
        "matrix": {"commit": MATRIX},
        "pairs": [cell | {"source": "wgsl", "target": "metal"}],
    }


def replay(monkeypatch, tmp_path, data, digest=NEW):
    monkeypatch.setattr(
        replay_coverage.replay_fuzz,
        "isolated",
        lambda job, packages: {"status": "accepted", "sha256": digest},
    )
    return replay_coverage.verify(data, HEAD, tmp_path)


def test_daily_replay_keeps_unchanged_diagnoses_and_never_closes_by_digest(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setattr(pairs, "keys", lambda rows: {})
    source = tmp_path / "coverage.json"
    proof = tmp_path / "replay.json"

    def scan(data, checked):
        report.write(data, source)
        proof.write_text(json.dumps(checked))
        parsed = []
        monkeypatch.setattr(cli, "_file", parsed.append)
        cli.main(
            [
                "--repository",
                "o/r",
                "file",
                "--coverage",
                str(source),
                "--matrix-replay",
                str(proof),
                "--allow-partial",
            ]
        )
        # A documentation-only comparison can normally edit or close. A replay cannot.
        history = History({MATRIX: changed(MATRIX, "docs/readme.md")})
        return cli._scans(parsed[0], history)

    old = rejected("countLeadingZeros")
    same = rejected("countTrailingZeros", NEW)
    data = measurement(old, same)
    checked = replay(monkeypatch, tmp_path, data)
    original, _ = engine.plan(scan(data, {}), [])
    assert len(original) == 2
    projected = scan(data, checked)
    updates, _ = engine.plan(projected, [])
    assert [a.key for a in updates] == [a.key for a in original]
    assert items_of(updates[1].body) == {"wgsl/metal/countTrailingZeros"}
    assert all("countLeadingZeros" not in a.body for a in updates)
    assert engine.plan(projected, applied(original)) == ([], 0)
    only = scan(measurement(old), checked)
    assert engine.plan(only, []) == ([], 0)
    assert engine.plan(only, applied(original)) == ([], 0)
    # A new measurement or a changed diagnostic must survive a stale sidecar.
    for fresh in (
        data | {"matrix": {"commit": HEAD}},
        measurement(old | {"detail": "new diagnostic"}, same),
    ):
        assert replay_coverage.project(fresh, HEAD, checked) is None
    for bad in ({"current": MATRIX}, {"measured": HEAD}, {"changed": {}}):
        assert replay_coverage.project(data, HEAD, checked | bad) is None
    assert engine.plan(scan(data, checked | {"changed": None}), [])[0] == original


def test_replay_requires_success_and_a_different_shader(monkeypatch, tmp_path, capsys):
    data = measurement(rejected("old"))
    for result in (
        {"status": "accepted", "sha256": OLD},
        {"status": "crash", "sha256": NEW},
        {"status": "refused"},
        {"status": "accepted", "sha256": "malformed"},
    ):
        monkeypatch.setattr(
            replay_coverage.replay_fuzz, "isolated", lambda *args: result
        )
        assert replay_coverage.verify(data, HEAD, tmp_path) == {}

    def timeout(*args):
        raise subprocess.TimeoutExpired("worker", 60)

    monkeypatch.setattr(replay_coverage.replay_fuzz, "isolated", timeout)
    assert replay_coverage.verify(data, HEAD, tmp_path) == {}
    assert "::warning::" in capsys.readouterr().out


def test_never_send_unbounded_unsafe_or_current_probes_to_worker(monkeypatch, tmp_path):
    def unexpected(*args):
        pytest.fail("unexpected replay")

    monkeypatch.setattr(replay_coverage.replay_fuzz, "isolated", unexpected)
    item = rejected("example")
    assert replay_coverage.verify(measurement(item), MATRIX, tmp_path) == {}
    for override in (
        {"suffix": "/../../bad"},
        {"source": "x" * (pairs.MAX_REPLAY_BYTES + 1)},
        {"sha256": None},
    ):
        altered = item | {"rejected": item["rejected"] | override}
        assert replay_coverage.verify(measurement(altered), HEAD, tmp_path) == {}
    for override in ({"outcome": "refused"}, {"runtime": "vulkan"}, {"rejected": None}):
        assert (
            replay_coverage.verify(measurement(item | override), HEAD, tmp_path) == {}
        )


def test_when_budget_runs_out_the_unchecked_findings_stay_visible(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(replay_coverage, "MAX_CHECKS", 1)
    data = measurement(rejected("one"), rejected("two"))
    proof = replay(monkeypatch, tmp_path, data)
    assert len(proof["changed"]) == 1
    (cell,) = replay_coverage.project(data, HEAD, proof)["pairs"]
    assert cell["features"] == [rejected("two")]
    assert cell["counts"]["wrong"] == 1


def test_worker_replays_the_same_filename_and_source_options(monkeypatch, tmp_path):
    item = rejected("half4 value;")
    item["rejected"]["suffix"] = ".hlsl"
    job = replay_coverage._job({"source": "hlsl", "target": "metal"}, item)

    def translate(path, **options):
        assert Path(path).name == "probe.hlsl"
        assert Path(path).read_text() == "half4 value;"
        assert options == {
            "backend": "metal",
            "source_backend": "directx",
            "format_output": False,
            "source_options": {"enable_16bit_types": True},
        }
        return "translation"

    monkeypatch.setattr("crosstl.translate", translate)
    result = worker.run_job(job, tmp_path)
    assert result["sha256"] == hashlib.sha256(b"translation").hexdigest()
    assert "translation" not in json.dumps(result)


def test_an_unchanged_shader_is_not_filtered_by_replaying_the_wrong_host_view(
    monkeypatch, tmp_path
):
    from tests.coverage.construct_grammar import construct_feature
    from tools.coverage import probes, runner

    name = "integer-storage-image"
    feature = construct_feature("opencl", name)
    probe = probes.build(feature, "opencl")
    shader = runner.translate(
        probe.source, probe.suffix, "directx", "opencl", **runner.probe_options(feature)
    )
    item = rejected(name, hashlib.sha256(shader.encode()).hexdigest())
    item["category"] = feature.category
    item["rejected"].update(source=probe.source, suffix=probe.suffix)
    data = measurement(item)
    data["pairs"][0].update(source="opencl", target="hlsl")
    monkeypatch.setattr(replay_coverage.replay_fuzz, "isolated", worker.run_job)
    assert replay_coverage.verify(data, HEAD, tmp_path) == {}


def test_replay_options_come_from_the_probe_definition_and_compiler_only():
    cell = {"source": "hlsl", "target": "glsl"}
    item = rejected("integer-storage-image") | {"category": "resource"}
    item["source_options"] = {"enable_16bit_types": False}
    item["rejected"].update(suffix=".hlsl", source_options={"img": "rgba32ui"})
    assert replay_coverage._job(cell, item)["source_options"] == {
        "enable_16bit_types": True,
        "storage_image_formats": {"img": "r32ui"},
    }
    for field in ("category", "name"):
        assert replay_coverage._job(cell, item | {field: None}) is None


def test_only_a_read_only_collector_rechecks_historical_rejections():
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/issue-tracker.yml").read_text())[
        "jobs"
    ]
    collector = jobs["measurements"]
    assert set(collector["permissions"].values()) == {"read"}
    (step,) = (s for s in collector["steps"] if "replay_coverage" in s.get("run", ""))
    assert "env" not in step and "GH_TOKEN" not in step["run"]
    assert "matrix-replay.json" in step["run"]
    action = (root / ".github/actions/track-issues/action.yml").read_text()
    assert '--matrix-replay "$measured/matrix-replay.json"' in action
    assert "replay_coverage" not in action
