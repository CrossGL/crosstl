"""Scheduled jobs need real measurements even if notes and scoreboards already exist."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.tracker import __main__ as cli
from tools.tracker import check_reports, engine
from tools.tracker.sources import conformance

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"


def rows(folder, entries):
    folder.mkdir(exist_ok=True)
    (folder / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in entries)
    )


def passed(route="translated", **fields):
    """The raw record emitted by the compiler checks and runner.evaluate."""
    runtime = "metal-apple"
    if "validation" not in fields:
        case = fields.get("case", "m_half_mul")
        config = fields.get("config", "strict")
        folder = f"/build area/{case}/metal/{route}"
        command = [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.1",
            "-c",
            f"{folder}/shader.metal",
            "-o",
            f"{folder}/{config}/shader.air",
            "-fno-fast-math" if config == "strict" else "-ffast-math",
        ]
        fields["validation"] = [dict(command=command, status="accepted", returncode=0)]
    return (
        dict(
            case="m_half_mul",
            language="metal",
            target="metal",
            config="strict",
            environment="vulkan1.1",
            route=route,
            runtime=runtime,
            outcome="preserved",
            sourceSHA256="a" * 64,
            inputSHA256="b" * 64,
            artifactSHA256=("a" if route == "reference" else "c") * 64,
            translation={"status": route},
            execution={"status": "executed", "runtime": runtime, "device": "Apple GPU"},
            outputSHA256="d" * 64,
            outputGuardIntact=True,
            inputUnchanged=True,
            readings={"spec": True},
            comparison={"n": 64, "mismatches": 0},
            numericalMatch=True,
        )
        | fields
    )


def checked(target, config="strict", *, case="g_add_wrap", route="translated"):
    """Commands recorded by the conformance validators."""
    folder = f"/build area/{case}/{target}/{route}"
    if target == "metal":
        return passed(
            route,
            case=case,
            config=config,
            language="metal" if route == "reference" else "glsl",
        )
    if target == "glsl":
        first = ["glslangValidator", "-S", "comp", f"{folder}/shader.comp"]
        second = None
        runtime = "opengl-llvmpipe"
    elif target == "hlsl":
        folder = folder.replace("/", "\\")
        dxc = r"C:\Program Files\DXC\dxc.EXE"
        output = rf"{folder}\{config}\shader.dxil"
        first = [
            dxc,
            rf"{folder}\shader.hlsl",
            "-T",
            "cs_6_8",
            "-E",
            "CSMain",
            "-HV",
            "2021",
            "-Fo",
            output,
            "-enable-16bit-types",
        ]
        if config == "strict":
            first.append("-Gis")
        second = [dxc, "-dumpbin", output]
        runtime = "d3d12-warp"
    else:
        output = f"{folder}/{config}/shader.spv"
        first = [
            "spirv-as",
            "--target-env",
            "vulkan1.1",
            f"{folder}/shader.spvasm",
            "-o",
            output,
        ]
        second = [
            "spirv-val",
            "--target-env",
            "vulkan1.1",
            "--scalar-block-layout",
            output,
        ]
        runtime = "vulkan-lavapipe"
    return passed(
        route,
        case=case,
        target=target,
        runtime=runtime,
        language=target if route == "reference" else "glsl",
        config=config,
        execution={"status": "executed", "runtime": runtime, "device": "software"},
        validation=[
            dict(command=cmd, status="accepted", returncode=0)
            for cmd in (first, second)
            if cmd is not None
        ],
    )


def compiled(row):
    result = dict(row, runtime="compile-only@darwin", outcome="compiled-only")
    for key in (
        "execution",
        "outputSHA256",
        "outputGuardIntact",
        "inputUnchanged",
        "numericalMatch",
        "comparison",
    ):
        del result[key]
    return result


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
        (
            checked(target, config, case="example")
            if target == "hlsl"
            else passed(case="example", target=target, config=config)
        )
        for target in sorted(targets)
        for config in ("strict", "relaxed")
    ]
    reference = [passed("reference", case="example")]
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

    stored = passed(route, case="x_metal_cmp_0")
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"cells": {scoreboard.key(stored): {}}}))
    # A permanent case may be newer than the pinned scoreboard.
    cases = [SimpleNamespace(id="new", lang="metal")]
    for name in ("translated", "reference"):
        configs = ["strict"] if name == "reference" else ["strict", "relaxed"]
        rows(
            tmp_path / name,
            [passed(name, case="new", config=c) for c in configs],
        )
    permanent = scoreboard.read_results(tmp_path / route / "results.jsonl")

    def check(*extra):
        rows(tmp_path / route, [*permanent, *extra])
        check_reports.conformance(tmp_path, {"metal"}, cases, board)

    check(stored)
    with pytest.raises(ValueError, match="x_metal_cmp_0"):
        check()
    with pytest.raises(ValueError, match="metal-apple"):
        check(compiled(stored))
    with pytest.raises(ValueError, match="Duplicate"):
        check(stored, stored)


@pytest.mark.parametrize(
    "damage",
    [
        {"execution": None},
        {"execution": {"status": "unavailable", "runtime": "metal-apple"}},
        {
            "execution": {
                "status": "executed",
                "runtime": "d3d12-warp",
                "device": "WARP",
            }
        },
        {"execution": {"status": "executed", "runtime": "metal-apple"}},
        {"outputGuardIntact": False},
        {"inputUnchanged": False},
        {"outputSHA256": "truncated"},
        {"numericalMatch": False},
        {"comparison": {"n": 64, "mismatches": 1}},
        {"comparison": {"n": 0, "mismatches": 0}},
        {"readings": {}},
        {"readings": {"spec": False}},
        {"outcome": "observed"},
        {"outcome": "compiled-only"},
        {"outcome": "refused"},
        {"outcome": "refused", "translation": {"status": "refused"}},
        {"artifactSHA256": None},
        {"translation": {"status": "translator-error"}},
        {"validation": []},
        {"validation": [{"status": "rejected", "returncode": 1}]},
        {"validation": [{"status": "accepted", "returncode": 1}]},
        {"validation": [{"status": "accepted", "returncode": False}]},
    ],
)
def test_unverified_result_cannot_clear_a_report(tmp_path, damage, monkeypatch, capsys):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    native = passed(config="relaxed")
    other = dict(native, case="other", outcome="translator-error")
    path = tmp_path / "translated"
    rows(tmp_path / "reference", [])
    rows(path, [dict(native, outcome="diverged", numericalMatch=False)])
    actions, _ = engine.plan(cli._conformance(args), [])
    issues = engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])
    rows(path, [native | damage, other])
    with pytest.raises(ValueError, match="m_half_mul"):
        check_reports.conformance(tmp_path, {"metal"}, [])
    with pytest.raises(ValueError, match="m_half_mul"):
        conformance.results(path / "results.jsonl")
    actions, _ = engine.plan(cli._conformance(args), issues)
    warning = capsys.readouterr().out
    assert "::warning::" in warning and "m_half_mul" in warning
    assert all(a.kind != "close" for a in actions)
    assert any(a.key == "conformance/other" and a.kind == "create" for a in actions)
    rows(path, [native])
    assert {
        a.key
        for a in engine.plan(cli._conformance(args), issues)[0]
        if a.kind == "close"
    } == {"conformance", "conformance/m_half_mul"}


@pytest.mark.parametrize("target", ["hlsl", "spirv"])
@pytest.mark.parametrize("route", ["translated", "reference"])
def test_validation_must_cover_the_same_shader_and_profile(tmp_path, target, route):
    folder = tmp_path / route
    result = checked(target, route=route)
    first, second = result["validation"]
    for pair in (
        [first],
        [second],
        [second, first],
        [first, first],
        [second, second],
        [first, dict(second, command=None)],
        [first, dict(second, command="partial")],
        [first, dict(second, command=[None])],
        [first, second, second],
        [first, dict(second, command=[*second["command"][:-1], "other"])],
        checked(target, "relaxed", route=route)["validation"],
        checked(target, case="different", route=route)["validation"],
        checked(target, route="reference" if route == "translated" else "translated")[
            "validation"
        ],
        [
            dict(
                step,
                command=[arg.replace("shader.", "stale.") for arg in step["command"]],
            )
            for step in (first, second)
        ],
    ):
        rows(folder, [dict(result, validation=pair)])
        with pytest.raises(ValueError, match="compiler"):
            conformance.results(folder / "results.jsonl")
    if target == "spirv":
        result["environment"] = "vulkan1.2"
    else:
        first["command"].remove("-Gis")
    rows(folder, [result])
    with pytest.raises(ValueError, match="compiler"):
        conformance.results(folder / "results.jsonl")


@pytest.mark.parametrize("target", ["glsl", "metal"])
@pytest.mark.parametrize("route", ["translated", "reference"])
@pytest.mark.parametrize("config", ["strict", "relaxed"])
def test_single_validation_must_check_the_right_shader(tmp_path, target, route, config):
    result = checked(target, config, route=route)
    folder = tmp_path / route
    (step,) = result["validation"]
    command = step["command"]
    source = 3 if target == "glsl" else 6

    def changed(index, value):
        edited = command.copy()
        edited[index] = value
        return [dict(step, command=edited)]

    if target == "metal":
        valid = [
            changed(0, "/usr/bin/xcrun"),
            *(changed(4, f"-std=metal{v}") for v in ("3.2", "4.0", "4.1")),
        ]
        invalid = [
            changed(0, "unrelated"),
            changed(2, "iphoneos"),
            changed(3, "metallib"),
            changed(4, "-std=metal99.9"),
            changed(4, "-std=c++17"),
            changed(5, "-E"),
            changed(7, "-c"),
            changed(8, command[8].replace("/build area/", "/other/")),
            changed(8, command[8].replace(f"/{config}/", "/debug/")),
            changed(9, "-ffast-math" if config == "strict" else "-fno-fast-math"),
        ]
    else:
        valid = [
            changed(0, r"C:\Program Files\Vulkan SDK\glslangValidator.exe"),
            changed(0, "/opt/bin/custom-glslang"),
            changed(source, "C:" + command[source].replace("/", "\\")),
        ]
        invalid = [changed(1, "-E"), changed(2, "frag")]
    for validation in ([step], *valid):
        rows(folder, [dict(result, validation=validation)])
        assert conformance.results(folder / "results.jsonl")
    for validation in (
        [dict(status="accepted", returncode=0)],
        [step, step],
        [dict(step, command=None)],
        [dict(step, command=[])],
        [dict(step, command=command[:-1])],
        [dict(step, command=[*command, "extra"])],
        changed(0, ""),
        changed(0, None),
        changed(source, command[source].replace("shader.", "other.")),
        *invalid,
    ):
        rows(folder, [dict(result, validation=validation)])
        with pytest.raises(ValueError, match="compiler"):
            conformance.results(folder / "results.jsonl")


@pytest.mark.parametrize("target", ["hlsl", "spirv", "glsl", "metal"])
@pytest.mark.parametrize("config", ["strict", "relaxed"])
def test_only_complete_validation_can_retire_a_rejection(
    tmp_path, target, config, monkeypatch
):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    path = tmp_path / "translated"
    good = checked(target, config)
    if target == "hlsl":
        good = dict(compiled(good), runtime="compile-only@linux")
    failed = dict(
        good if target == "hlsl" else compiled(good),
        runtime=good["runtime"],
        outcome="invalid",
        validation=[dict(good["validation"][0], status="rejected", returncode=1)],
    )
    rows(tmp_path / "reference", [])
    rows(path, [failed])
    actions, _ = engine.plan(cli._conformance(args), [])
    issues = engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])
    assert {i.key for i in issues} == {"conformance", "conformance/g_add_wrap"}
    other = dict(
        failed,
        case="other",
        outcome="translator-error",
        translation={"status": "translator-error"},
        validation=[],
    )
    incomplete = [
        checked(target, config, case="different")["validation"],
        checked(target, config, route="reference")["validation"],
    ]
    if len(good["validation"]) == 2:
        incomplete.extend([step] for step in good["validation"])
    else:
        incomplete.append([dict(good["validation"][0], command=[])])
    for validation in incomplete:
        rows(path, [dict(good, validation=validation), other])
        with pytest.raises(ValueError, match="compiler"):
            check_reports.conformance(tmp_path, {target}, [])
        actions, _ = engine.plan(cli._conformance(args), issues)
        assert not any(a.kind == "close" for a in actions)
        assert any(a.key == "conformance/other" and a.kind == "create" for a in actions)
    rows(path, [good])
    check_reports.conformance(tmp_path, {target}, [])
    assert {
        a.key
        for a in engine.plan(cli._conformance(args), issues)[0]
        if a.kind == "close"
    } == {i.key for i in issues}


@pytest.mark.parametrize("same_file", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_disputed_reads_preserve_independent_failures(
    tmp_path, same_file, reverse, monkeypatch
):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    row = passed()
    left, right = row, dict(row, outcome="translator-error")
    if reverse:
        left, right = right, left
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = [left, dict(row, case="other", outcome="invalid")]
    if same_file:
        first.append(right)
    else:
        rows(b / "translated", [right])
    rows(a / "translated", first)
    (scan,) = cli._conformance(args)
    assert {f.key for f in scan.findings} == {"conformance/other", "conformance"}
    assert all("m_half_mul" not in item for item in scan.observed)
    args.allow_partial = False
    with pytest.raises(ValueError, match="overlap|Repeated"):
        cli._conformance(args)


def test_unverified_profile_stays_in_scope_for_legacy_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    rows(tmp_path / "translated", [passed(), passed(config="relaxed", execution=None)])
    (scan,) = cli._conformance(args)
    assert any("|strict|" in item for item in scan.observed)
    assert "m_half_mul" not in scan.observed
    rows(tmp_path / "translated", [passed(), passed(config="relaxed")])
    (scan,) = cli._conformance(args)
    assert "m_half_mul" in scan.observed


@pytest.mark.parametrize(
    "outcome", ["diverged", "memory-corruption", "driver-rejected", "runtime-error"]
)
def test_compile_only_profiles_cannot_report_device_failures(
    tmp_path, outcome, monkeypatch
):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    good = dict(compiled(checked("hlsl")), runtime="compile-only@linux")
    folder = tmp_path / "translated"
    rows(tmp_path / "reference", [])
    rejected = dict(good["validation"][0], status="rejected", returncode=1)
    rows(folder, [dict(good, outcome="invalid", validation=[rejected])])
    actions, _ = engine.plan(cli._conformance(args), [])
    issues = engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])

    # A real device report in the same file remains actionable, even without a readback.
    device = dict(
        compiled(checked("hlsl", case="other")), runtime="d3d12-warp", outcome=outcome
    )
    rows(folder, [dict(good, outcome=outcome), device])
    with pytest.raises(ValueError, match="compile-only"):
        check_reports.conformance(tmp_path, {"hlsl"}, [])
    with pytest.raises(ValueError, match="compile-only"):
        conformance.results(folder / "results.jsonl")
    (scan,) = cli._conformance(args)
    assert {f.key for f in scan.findings} == {"conformance/other", "conformance"}
    assert all("g_add_wrap" not in item for item in scan.observed)
    assert not any(a.kind == "close" for a in engine.plan([scan], issues)[0])

    rows(folder, [good])
    assert {
        a.key
        for a in engine.plan(cli._conformance(args), issues)[0]
        if a.kind == "close"
    } == {"conformance/g_add_wrap", "conformance"}


def test_compile_only_profiles_keep_early_failures(tmp_path):
    failures = [
        dict(compiled(checked("hlsl", case=name)), outcome=name)
        for name in ("translator-error", "interface-changed", "timeout", "worker-error")
    ]
    rows(tmp_path / "translated", failures)
    rows(tmp_path / "reference", [])
    check_reports.conformance(tmp_path, {"hlsl"}, [])
    records = conformance.results(tmp_path / "translated/results.jsonl")
    assert list(records.values()) == failures


def test_observations_compiles_and_refusals_have_distinct_evidence(tmp_path):
    observed = passed(
        outcome="observed",
        readings={"A": False, "B": False},
        comparison={"n": 64, "mismatches": 3},
        numericalMatch=False,
    )
    refused = compiled(passed(case="recursion"))
    refused.update(outcome="refused", translation={"status": "refused"})
    del refused["artifactSHA256"], refused["validation"]
    rows(tmp_path / "translated", [observed, compiled(passed()), refused])
    records = conformance.results(tmp_path / "translated" / "results.jsonl")
    assert {r["outcome"] for r in records.values()} == {
        "observed",
        "compiled-only",
        "refused",
    }
    rows(tmp_path / "reference", [passed("reference", artifactSHA256="f" * 64)])
    with pytest.raises(ValueError, match="m_half_mul"):
        conformance.results(tmp_path / "reference" / "results.jsonl")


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
