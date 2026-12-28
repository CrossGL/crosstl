"""Scheduled jobs need real measurements even if notes and scoreboards already exist."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.tracker import check_reports

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"


def rows(folder, entries):
    folder.mkdir(exist_ok=True)
    (folder / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in entries)
    )


def test_corpus_needs_each_distinct_source_on_each_target(tmp_path):
    (tmp_path / "summary.json").write_text('{"units": 2}')
    (tmp_path / "toolchains.md").write_text("Linux")
    args = ["corpus", str(tmp_path), "--targets", "glsl,spirv"]
    with pytest.raises(FileNotFoundError):
        check_reports.main(args)
    entries = [
        dict(slice=name, unit="main.cl", target=target, outcome="refused")
        for name in ("a", "b")
        for target in ("glsl", "spirv")
    ]
    rows(tmp_path, entries)
    check_reports.main(args)
    rows(tmp_path, entries[:-1] + [entries[1]])
    with pytest.raises(ValueError, match="1/2 units for spirv"):
        check_reports.main(args)


def test_corpus_checks_the_pinned_inventory_even_when_the_summary_shrinks(
    tmp_path, monkeypatch
):
    from tests.conformance.corpus import run

    manifest = {"slices": {"lib": {"units": [{"path": "a"}, {"path": "b"}]}}}
    monkeypatch.setattr(run, "load", lambda: manifest)
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"cells": {"lib": {"metal": "UR"}}}))
    args = ["corpus", str(tmp_path), "--targets", "metal", "--scoreboard", str(board)]

    def check(*names):
        units = len(set(names))
        (tmp_path / "summary.json").write_text(json.dumps({"units": units}))
        rows(
            tmp_path,
            [
                dict(
                    slice="lib",
                    unit=name,
                    target="metal",
                    cell=f"lib:{name}|metal",
                    outcome="usable",
                )
                for name in names
            ],
        )
        check_reports.main(args)

    check("a", "b")
    with pytest.raises(ValueError, match=r"lib:b\|metal"):
        check("a")
    with pytest.raises(ValueError, match=r"lib:b\|metal"):
        check("a", "c")
    with pytest.raises(ValueError, match="Duplicate"):
        check("a", "b", "a")


@pytest.mark.parametrize("route", ["translated", "reference"])
def test_conformance_needs_each_expected_route_and_configuration(tmp_path, route):
    cases = [SimpleNamespace(id="example", lang="metal")]
    targets = {"hlsl", "metal"}
    translated = [
        dict(
            case="example",
            target=target,
            config=config,
            route="translated",
            outcome="preserved",
        )
        for target in sorted(targets)
        for config in ("strict", "relaxed")
    ]
    reference = [dict(translated[2], route="reference")]
    rows(tmp_path / "translated", translated)
    rows(tmp_path / "reference", reference)
    check_reports.conformance(tmp_path, targets, cases)
    rows(tmp_path / route, translated[:-1] if route == "translated" else [])
    with pytest.raises(ValueError, match=f"Missing {route} result"):
        check_reports.conformance(tmp_path, targets, cases)


@pytest.mark.parametrize("route", ["translated", "reference"])
def test_conformance_needs_the_generated_cases_and_runtimes_from_the_profile(
    tmp_path, route
):
    from tests.conformance import scoreboard

    stored = dict(
        case="x_metal_cmp_0",
        language="metal",
        target="metal",
        config="strict",
        route=route,
        environment="vulkan1.1",
        runtime="metal-apple",
        outcome="preserved",
    )
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"cells": {scoreboard.key(stored): {}}}))
    # A permanent case may be newer than the pinned scoreboard.
    cases = [SimpleNamespace(id="new", lang="metal")]
    for name in ("translated", "reference"):
        configs = ["strict"] if name == "reference" else ["strict", "relaxed"]
        rows(
            tmp_path / name,
            [dict(stored, case="new", route=name, config=c) for c in configs],
        )
    permanent = scoreboard.read_results(tmp_path / route / "results.jsonl")

    def check(*extra):
        rows(tmp_path / route, [*permanent, *extra])
        check_reports.conformance(tmp_path, {"metal"}, cases, board)

    check(stored)
    with pytest.raises(ValueError, match="x_metal_cmp_0"):
        check()
    with pytest.raises(ValueError, match="metal-apple"):
        check(dict(stored, runtime="compile-only@darwin", outcome="compiled-only"))
    with pytest.raises(ValueError, match="Duplicate"):
        check(stored, stored)


def test_fuzz_counts_importers_preprocessing_and_each_crossgl_output(tmp_path):
    importers = {
        "cgl": SimpleNamespace(backends=("wgsl", "gles")),
        "opencl": SimpleNamespace(backends=("cgl",)),
        "preprocessor": SimpleNamespace(backends=("preprocess",)),
    }
    outcomes = {
        "valid|wgsl|accepted": 1,
        "seed|wgsl|refused": 1,
        "valid|gles|refused": 2,
    }
    results = {
        "cgl": {"inputs": 2, "outcomes": outcomes},
        "opencl": {"inputs": 1, "outcomes": {"valid|cgl|accepted": 1}},
        "preprocessor": {"inputs": 1, "outcomes": {"valid|preprocess|accepted": 1}},
    }

    def check():
        (tmp_path / "summary.json").write_text(json.dumps({"importers": results}))
        check_reports.fuzz(tmp_path, importers)

    check()
    del outcomes["valid|gles|refused"]
    with pytest.raises(ValueError, match="0/2 for cgl to gles"):
        check()
    outcomes["valid|gles|refused"] = 2
    del results["opencl"]
    with pytest.raises(ValueError, match="No fuzz inputs measured for opencl"):
        check()


@pytest.mark.parametrize("workflow", ["corpus", "conformance", "fuzz"])
def test_a_failed_scheduled_check_still_uploads_partial_results(workflow):
    job = "native" if workflow == "conformance" else workflow
    config = yaml.safe_load((WORKFLOWS / f"{workflow}.yml").read_text())
    steps = config["jobs"][job]["steps"]
    command = f"python -m tools.tracker.check_reports {workflow} "
    (index,) = (i for i, step in enumerate(steps) if command in step.get("run", ""))
    check, upload = steps[index : index + 2]
    assert check["if"] == "${{ success() && github.event_name == 'schedule' }}"
    if workflow != "fuzz":
        assert check["env"]["TARGETS"] == "${{ matrix.targets }}"
        assert '--targets "$TARGETS"' in check["run"]
        assert f'--scoreboard "${workflow.upper()}_SCOREBOARD"' in check["run"]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["if"] == "${{ !cancelled() }}"
