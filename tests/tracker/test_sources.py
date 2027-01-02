"""What each measurement becomes: the findings of :mod:`tools.tracker.sources`."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report
from tools.coverage import causes, entries, execution, runner
from tools.labels import load as load_labels
from tools.tracker import engine, text
from tools.tracker.client import issue_from
from tools.tracker.model import items_of
from tools.tracker.sources import conformance, corpus, coverage, fuzz, runs

ROOT = Path(__file__).resolve().parents[2]
DECLARED = {label.name for label in load_labels()}


def undeclared(name):
    return (
        f"project.translate.undeclared-function: UndeclaredFunctionError: function '{name}' is not declared"
        " (target rust) [project.translate.undeclared-function]"
    )


def gap(name, detail, outcome="refused", group="arch", category="function"):
    return {
        "name": name,
        "category": category,
        "group": group,
        "outcome": outcome,
        "detail": detail,
    }


def good(name, category="function"):
    return gap(name, "", "supported", category=category)


def matrix_cell(source, target, *features):
    row = backend_row(source, "output", list(features))
    return {
        "source": source,
        "target": target,
        "score": row["score"],
        "counts": row["counts"],
        "features": row["features"],
    }


def by_key(scan):
    return {finding.key: finding for finding in scan.findings}


# --- Coverage rows


def test_refusals_of_one_family_and_code_are_one_issue():
    row = backend_row(
        "rust",
        "input",
        [
            gap("sin_pi", undeclared("sin_pi")),
            gap("cos_pi", undeclared("cos_pi")),
            gap("Quat::lerp", undeclared("lerp"), group="quat"),
            gap("tan_pi", "project.translate.rust-refused: RustRefusal: no tan_pi"),
            gap("broken", "crash", "wrong"),
            gap("later", "", "untested"),
            good("abs"),
        ],
    )
    scan = coverage.rows(coverage_report(row), "o/r")
    found = by_key(scan)
    assert set(found) == {
        "refusal/rust/input/arch/undeclared-function",
        "refusal/rust/input/arch/rust-refused",
        "refusal/rust/input/quat/undeclared-function",
    }
    both = found["refusal/rust/input/arch/undeclared-function"]
    assert both.title == "Rust input: add the missing `arch` functions"
    assert both.parent == "tracking/rust/input"
    assert both.weight == 2
    assert items_of(both.body) == {"rust/input/cos_pi", "rust/input/sin_pi"}
    assert "good first issue" in both.labels
    assert "--backend rust --direction input --feature cos_pi" in both.body
    one = found["refusal/rust/input/quat/undeclared-function"]
    assert one.title == "Rust input: support `Quat::lerp`"
    assert scan.owned == ("refusal/rust/input/",)
    assert scan.unmeasured == {"rust/input/later"}


def test_a_family_that_only_names_instructions_falls_back_to_the_category():
    feature = gap("loop", "", group="OpLoopMerge OpIAdd", category="control-flow")
    assert coverage.family(feature) == "control-flow"
    assert coverage.family(feature | {"group": "OpFOrdLessThan"}) == "control-flow"
    assert coverage.family(feature | {"group": "RayQuery"}) == "RayQuery"


def test_a_row_that_was_not_measured_owns_no_issue():
    row = backend_row("rust", "input", [gap("a", "", "untested")])
    scan = coverage.rows(coverage_report(row), "o/r")
    assert (scan.findings, scan.owned) == ([], ())


# --- Translation matrix


@pytest.fixture
def matrix_report(monkeypatch):
    # A feature's semantic key is its own name here, so rows and cells are matched by name.
    monkeypatch.setattr(
        coverage.pairs,
        "keys",
        lambda rows: {
            (row["language"], feature["category"], feature["name"]): feature["name"]
            for row in rows
            for feature in row["features"]
        },
    )
    names = ("a", "b", "c", "d", "e", "f", "g")
    cannot = "project.translate.metal-refused: MetalRefusal: no such pointer"
    return coverage_report(
        backend_row("cuda", "input", [gap("a", "x"), *map(good, names[1:])]),
        backend_row("hip", "input", [good(name) for name in names]),
        backend_row("metal", "output", [gap("b", "x"), good("a"), *map(good, "cdefg")]),
    ) | {
        "pairs": [
            matrix_cell(
                "cuda",
                "metal",
                gap("a", "in the CUDA row"),
                gap("b", "in the Metal row"),
                gap("c", cannot),
                gap("d", cannot),
                gap("e", "probe.metal:3:4: error: no member 'x'", "wrong"),
                gap("f", "project.translate.metal-stage-unsupported: E: no mesh stage"),
                gap("g", "project.translate.other: OtherError: alone"),
            ),
            matrix_cell("hip", "metal", gap("c", cannot), gap("d", "", "untested")),
        ]
    }


def test_the_matrix_files_only_what_no_row_has(matrix_report):
    scan = coverage.matrix(matrix_report, "o/r")
    causes_ = [f for f in scan.findings if not f.structural]
    assert sorted((f.weight, f.file, f.title) for f in causes_) == [
        (1, True, "CUDA to Metal: alone"),
        (1, True, "CUDA to Metal: no member 'x'"),
        (3, True, "CUDA and HIP to Metal: no such pointer"),
    ]
    assert {f.parent for f in causes_} == {"matrix/metal"}
    wrong = next(f for f in causes_ if "member" in f.title)
    assert {"bug", "priority:medium", "backend:metal"} <= set(wrong.labels)
    assert "--source-backend cuda --backend metal" in wrong.body
    assert all("--execute" not in f.body for f in causes_)
    tracking = by_key(scan)["matrix/metal"]
    # The index also lists the gaps still waiting behind the filing limit.
    assert "CUDA `g`: `alone`" in tracking.body
    assert scan.owned == ("matrix/metal/", "matrix/metal")
    assert scan.unmeasured == {"hip/metal/d"}


def test_a_single_refusal_gets_a_reproducible_issue_after_higher_priority_work(
    matrix_report,
):
    scan = coverage.matrix(matrix_report, "o/r")
    actions, waiting = engine.plan([scan], [], new=2)
    assert waiting == 1
    state = engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])
    actions, waiting = engine.plan([scan], state, new=2)
    assert waiting == 0
    assert len(actions) == 1
    action = actions[0]
    assert (action.kind, action.title) == ("create", "CUDA to Metal: alone")
    assert "--feature g" in action.body
    assert items_of(action.body) == {"cuda/metal/g"}
    state = engine.applied(state, [(action, 4, 4)])
    assert engine.plan([scan], state) == ([], 0)


def test_wrong_output_is_not_hidden_by_a_row_refusal_or_an_unrelated_bug(matrix_report):
    cell = matrix_report["pairs"][0]
    row = matrix_report["backends"][0]
    row["features"][1] = gap("b", "an unrelated bug", "wrong")
    row["features"][2] = gap("c", "same failure", "wrong")
    cell["features"] = [
        gap("a", "compiler rejects the translation", "wrong"),
        gap("b", "another failure", "wrong"),
        gap("c", "same failure", "wrong"),
    ]
    matrix_report["pairs"] = [cell]
    assert [f["name"] for _, f in coverage.own_gaps(matrix_report)] == ["a", "b"]


def test_missing_semantic_keys_do_not_merge_unrelated_row_and_matrix_gaps(
    matrix_report, monkeypatch
):
    monkeypatch.setattr(coverage.pairs, "keys", lambda _: {})
    assert any(f["name"] == "g" for _, f in coverage.own_gaps(matrix_report))


def test_ir_limitations_reuse_the_output_issue_without_relabelling_input_failures():
    feature = gap("foo", undeclared("foo"))
    report = coverage_report(
        backend_row("rust", "input", [feature]),
        backend_row("rust", "output", [feature]),
        backend_row("crossgl", "ir", [feature | {"members": ["rust/foo"]}]),
    )
    findings = by_key(coverage.rows(report, "o/r"))
    assert len(findings) == 2
    outgoing = findings["refusal/rust/output/arch/undeclared-function"]
    assert {"backend:rust", "backend:crossgl"} <= set(outgoing.labels)
    assert "CrossGL IR" in outgoing.body and "--direction output" in outgoing.body
    assert (
        "backend:crossgl" not in findings[
            "refusal/rust/input/arch/undeclared-function"
        ].labels
    )


def test_matrix_groups_an_unexpected_translation_error_before_compilation(
    matrix_report, monkeypatch
):
    import crosstl

    def broken(*args, **kwargs):
        raise TypeError("_refuse() takes 1 positional argument but 2 were given")

    monkeypatch.setattr(crosstl, "translate", broken)
    with pytest.raises(runner.Broken) as error:
        runner.translate("void main() {}", ".vert", "slang", "opengl")
    detail = str(error.value)
    names = ("clip-distance", "cull-distance")
    matrix_report["pairs"] = [
        matrix_cell(
            source,
            "slang",
            *(gap(name, detail, "wrong", category="graphics") for name in names),
        )
        for source in ("glsl", "gles")
    ]
    [finding] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert finding.key == "matrix/slang/0f08e8e3bcef"
    assert items_of(finding.body) == {
        f"{source}/slang/{name}" for source in ("glsl", "gles") for name in names
    }
    assert finding.weight == 4 and "priority:medium" in finding.labels
    assert "the check recorded `TypeError`" in finding.body and detail in finding.body
    assert "CrossTL writes Slang" not in finding.body
    assert "typed diagnostic" in finding.body
    assert "--backend glsl --direction input --feature clip-distance" in finding.body


@pytest.mark.parametrize(
    "detail,outcome,exception",
    [
        ("AssertionError", "wrong", True),
        ("IndexError: missing input", "wrong", True),
        ("project.translate.bad: ValueError: missing input", "refused", False),
        ("TypeError: missing input", "refused", False),
        ("probe.slang:3: error: TypeError: missing input", "wrong", False),
        ("ShaderError: missing input", "wrong", False),
        ("TypeError: missing input\nprobe.slang:3: error", "wrong", False),
    ],
)
def test_matrix_exception_does_not_replace_other_verdicts(
    matrix_report, detail, outcome, exception
):
    feature = gap("clip-distance", detail, outcome, category="graphics")
    matrix_report["pairs"] = [matrix_cell("glsl", "slang", feature)]
    [finding] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert ("the check recorded" in finding.body) == exception
    if outcome == "refused":
        assert "CrossTL refuses to write Slang" in finding.body
    elif not exception:
        assert "CrossTL writes Slang" in finding.body


@pytest.mark.parametrize(
    "evidence",
    [
        {"runtime": "vulkan-lavapipe"},
        {"linked": "opengles-llvmpipe"},
        {"unrun": ["on d3d12-warp, no readback"]},
        {"runtime_failures": {"d3d12-warp": "shader rejected"}},
        {"rejected": {"source": "original shader"}},
        {"validation_timeout": "translation"},
    ],
)
def test_matrix_exception_requires_an_unambiguous_diagnostic(evidence):
    feature = gap("clip-distance", "TypeError: bad shader", "wrong")
    assert not coverage._reported_exception(feature | evidence)


def test_matrix_exception_does_not_hide_compiler_evidence_in_the_same_group(
    matrix_report,
):
    failures = [
        gap("clip-distance", "TypeError: failure", "wrong", category="graphics"),
        gap(
            "cull-distance",
            "TypeError: failure\nprobe.slang:3: error",
            "wrong",
            category="graphics",
        ),
    ]
    matrix_report["pairs"] = [matrix_cell("glsl", "slang", *failures)]
    [finding] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert finding.weight == 2 and "the check recorded" not in finding.body


def test_output_the_reference_tool_accepts_but_that_computes_something_else_is_urgent():
    detail = (
        "on vulkan-lavapipe as SPIR-V from glslangValidator and rust-gpu, the translation computes different"
        " results from the native probe"
    )
    assert coverage._silent({"detail": detail})
    assert not coverage._silent({"detail": "probe.rs:3:4: error: no"})


@pytest.mark.parametrize(
    "module",
    ["float helper() { return 1; }", "__kernel void f(__global int* outp) {}"],
)
def test_a_missing_entry_or_output_is_urgent_and_reuses_an_identical_output_bug(
    matrix_report,
    module,
):
    detail = entries.missing("opencl", "compute", module, probe="outp[i] = 1;")
    failure = gap("f", detail, "wrong")
    matrix_report["pairs"] = [
        matrix_cell(source, "opencl", failure) for source in ("cuda", "hip")
    ]
    matrix_report["backends"].append(backend_row("opencl", "output", [good("f")]))

    def findings():
        return [
            f
            for f in coverage.matrix(matrix_report, "o/r").findings
            if not f.structural
        ]

    [finding] = findings()
    assert finding.weight == 2 and "priority:high" in finding.labels
    matrix_report["backends"][-1] = backend_row("opencl", "output", [failure])
    assert not findings()


def test_matrix_replay_translates_with_the_measured_image_view(
    matrix_report, monkeypatch, tmp_path
):
    from tests.coverage.construct_grammar import construct_feature
    from tools.coverage import probes

    name = "integer-storage-image"
    detail = f"on vulkan-lavapipe, the translation {execution.REBOUND}"
    item = gap(name, detail, "wrong", category="resource")
    matrix_report["pairs"] = [matrix_cell("opencl", "hlsl", item)]
    [issue] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    # A per-probe view takes precedence over a compiler-wide default.
    monkeypatch.setitem(
        runner.SOURCE_OPTIONS, "opencl", {"storage_image_formats": {"img": "rgba32ui"}}
    )
    [replay] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert replay.key == issue.key and replay.body == issue.body
    assert (
        "python - probes/opencl-input/integer-storage-image/probe.* <<'PY'"
        in replay.body
    )
    assert "--runtimes vulkan-lavapipe --execute" in replay.body
    program = replay.body.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    feature = construct_feature("opencl", name)
    probe = probes.build(feature, "opencl")
    path = tmp_path / ("probe" + probe.suffix)
    path.write_text(probe.source)
    output = subprocess.run(
        [sys.executable, "-", str(path)],
        input=program,
        text=True,
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    expected = runner.translate(
        probe.source, probe.suffix, "directx", "opencl", **runner.probe_options(feature)
    )
    assert output.stdout == expected
    assert "RWTexture2D<uint> img" in expected


def test_construct_replay_keeps_the_metal_image_view(matrix_report):
    name = "unorm-storage-image"
    detail = f"on vulkan-lavapipe, the translation {execution.DIVERGED}\n{execution.STAND_IN}, because no metal probe runs on this runtime."
    item = gap(name, detail, "wrong", category="resource")
    matrix_report["pairs"] = [matrix_cell("metal", "spirv", item)]
    [issue] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert issue.key == f"construct/metal/{name}"
    assert "'storage_image_formats': {'img': 'rgba8'}" in issue.body
    assert "--runtimes vulkan-lavapipe --execute" in issue.body


def test_hlsl_replay_combines_the_image_view_and_compiler_precision(matrix_report):
    item = gap(
        "integer-storage-image", "the output was rejected", "wrong", category="resource"
    )
    matrix_report["pairs"] = [matrix_cell("hlsl", "glsl", item)]
    [issue] = [
        f for f in coverage.matrix(matrix_report, "o/r").findings if not f.structural
    ]
    assert "'enable_16bit_types': True" in issue.body
    assert "'storage_image_formats': {'img': 'r32ui'}" in issue.body
    assert "--execute" not in issue.body


@pytest.mark.parametrize(
    ("source", "name", "failure", "stand_in"),
    [
        ("glsl", "findLSB", execution.DIVERGED, False),
        ("rust", "a feature's name", execution.REJECTED, False),
        ("mojo", "signed-division", execution.DIVERGED, True),
    ],
)
def test_matrix_runtime_issues_replay_the_device_check(
    matrix_report, source, name, failure, stand_in
):
    detail = f"on vulkan-lavapipe, the translation {failure}"
    if stand_in:
        detail += (
            f"\n{execution.STAND_IN}, because no {source} probe runs on this runtime."
        )
    matrix_report["pairs"] = [matrix_cell(source, "spirv", gap(name, detail, "wrong"))]
    scan = coverage.matrix(matrix_report, "o/r")
    [finding] = [f for f in scan.findings if not f.structural]
    assert finding.key.startswith("construct/" if stand_in else "matrix/")
    assert "python -m crosstl translate " in finding.body
    [replay] = [
        shlex.split(line)
        for line in finding.body.splitlines()
        if line.startswith("python -m tools.coverage run ") and "--execute" in line
    ]
    assert replay[replay.index("--backend") + 1] == "spirv"
    assert replay[replay.index("--pairs") + 1] == "published/coverage.json"
    assert replay[replay.index("--feature") + 1] == name
    assert replay[replay.index("--runtimes") + 1] == "vulkan-lavapipe"
    assert replay[replay.index("--output") + 1] == "replay.json"
    # Strict mode could discard the report when a different source has an idle probe of the same name.
    assert "--strict" not in replay and "--direction" not in replay
    assert "`features/pairs/`" in finding.body
    assert f"{source} to spirv {name}" in finding.body


def test_a_construct_that_computes_something_else_is_one_issue_for_all_targets(
    monkeypatch,
):
    monkeypatch.setattr(coverage.pairs, "keys", lambda rows: {})
    differs = (
        f"on vulkan-lavapipe as SPIR-V from dxc, the translation {execution.DIVERGED}\n64 output words differ.\n"
        f"{execution.STAND_IN}, because no mojo probe runs on this runtime."
    )
    bump, divide = "inout-parameter", "signed-division"
    into = {
        target: matrix_cell(
            "mojo", target, gap(bump, differs, "wrong"), gap(divide, *result)
        )
        for target, result in (
            ("glsl", (differs, "wrong")),
            ("hlsl", (differs, "wrong")),
            ("wgsl", ("", "untested")),
        )
    }
    report = coverage_report() | {
        "pairs": [cell | {"executed": 2} for cell in into.values()]
    }
    scan = coverage.matrix(report, "o/r")
    issues = {f.key: f for f in scan.findings if not f.structural}
    assert set(issues) == {f"construct/mojo/{bump}", f"construct/mojo/{divide}"}
    finding = issues[f"construct/mojo/{bump}"]
    assert finding.title == (
        "Mojo `inout-parameter` computes something else in GLSL, HLSL and WGSL output"
    )
    assert {"bug", "backend:mojo", "direction:input", "priority:high"} <= set(
        finding.labels
    )
    assert set(finding.labels) <= DECLARED
    assert finding.milestone == "Same results"
    assert "--source-backend mojo --backend opengl" in finding.body
    # One target without a result leaves the issue open.
    assert items_of(finding.body) >= {f"runtime/vulkan-lavapipe/mojo/wgsl/{bump}"}
    assert f"mojo/wgsl/{divide}" in scan.unmeasured
    assert "construct/mojo/" in scan.owned
    # A matrix that was only compiled closes no issue about what a translation computes.
    report["pairs"] = [
        matrix_cell("mojo", "glsl", good(bump), good(divide)) | {"executed": 0}
    ]
    assert "construct/mojo/" not in coverage.matrix(report, "o/r").owned


def test_a_report_without_a_matrix_leaves_its_issues_alone():
    scan = coverage.matrix(coverage_report(), "o/r")
    assert (scan.findings, scan.owned) == ([], ())


# --- Corpus


def cell(unit, target, outcome="refused", message="", name="ours", **extra):
    return {
        "cell": f"{name}:{unit}|{target}",
        "slice": name,
        "unit": unit,
        "language": "cuda",
        "target": target,
        "feasibility": "feasible",
        "outcome": outcome,
        "message": message,
        "diagnosticCode": "project.translate.x" if outcome == "refused" else None,
        "seconds": 0.1,
    } | extra


MANIFEST = {
    "projects": {"p": {"repository": "https://example.test/p", "commit": "c0"}},
    "slices": {
        "ours": {
            "project": "p",
            "language": "cuda",
            "units": [
                {"path": "a.cu", "source": "src/a.cu"},
                {"path": "b.cu"},
                {"path": "c.cu"},
            ],
        },
        "other": {"project": "p", "language": "metal", "units": [{"path": "m.metal"}]},
    },
}


def refused_type(name, target):
    return f"type '{name}' is not declared (target {target}) [project.translate.undeclared-type]"


def test_programs_that_fail_alike_share_an_issue_across_targets():
    records = [
        cell("a.cu", "hlsl", message=refused_type("T", "directx")),
        cell("a.cu", "glsl", message=refused_type("T", "opengl")),
        cell("b.cu", "hlsl", message=refused_type("Pair", "directx")),
        cell("b.cu", "glsl", "usable"),
        cell("c.cu", "hlsl", "invalid", "c.hlsl\nc.cu.hlsl:3:4: error: no 'x'\n"),
        cell("c.cu", "essl", feasibility="infeasible"),
    ]
    (scan,) = corpus.scan(records, MANIFEST, "o/r")
    found = [f for f in scan.findings if not f.structural]
    assert sorted((f.weight, f.title) for f in found) == [
        (1, "Real CUDA programs to HLSL: no 'x'"),
        (2, "Real CUDA programs: type 'T' is not declared"),
    ]
    shared = max(found, key=lambda f: f.weight)
    assert shared.parent == "corpus/cuda"
    assert "https://example.test/p/blob/c0/src/a.cu" in shared.body
    assert "--slices ours --units a.cu --targets glsl,hlsl" in shared.body
    assert "| HLSL | 3 | 0 |" in by_key(scan)["corpus/cuda"].body
    # A slice that did not run keeps its issues.
    assert {"slice:other", "other:m.metal|hlsl", "ours:c.cu|glsl"} <= scan.unmeasured
    assert "slice:ours" in scan.unmeasured  # Metal and SPIR-V have no measurements.


def test_a_partial_corpus_cannot_resolve_the_cross_platform_summary():
    failed = [cell("a.cu", "hlsl", message=refused_type("T", "directx"))]
    scans = corpus.scan(failed, MANIFEST, "o/r")
    actions, _ = engine.plan(scans, [])
    issues = engine.applied([], [(a, i, i) for i, a in enumerate(actions, 1)])
    assert any(issue.key == "corpus/cuda" for issue in issues)
    records = [
        cell(name, target, "usable")
        for name in ("a.cu", "b.cu", "c.cu")
        for target in ("metal", "glsl", "essl", "hlsl", "spirv")
    ]
    mac = [row for row in records if row["target"] == "metal"]
    assert engine.plan(corpus.scan(mac, MANIFEST, "o/r"), issues) == ([], 0)
    actions, _ = engine.plan(corpus.scan(records, MANIFEST, "o/r"), issues)
    assert len(actions) == len(issues)
    assert all(action.kind == "close" for action in actions)


def test_webgl_refusals_are_grouped_by_code():
    records = [
        cell(
            unit,
            "essl",
            message=f"no {unit}",
            diagnosticCode="project.translate.webgl-lowering-unsupported",
        )
        for unit in ("a.cu", "b.cu")
    ]
    (scan,) = corpus.scan(records, MANIFEST, "o/r")
    (found,) = (f for f in scan.findings if not f.structural)
    assert found.title == "Real programs to WebGL: webgl lowering unsupported"
    assert found.parent == "corpus/webgl"


def test_slow_programs_are_listed_in_bands_and_noise_does_not_move_them():
    def slow(seconds):
        records = [
            cell("a.cu", "hlsl", "usable", seconds=seconds),
            cell("b.cu", "hlsl", "timeout", seconds=300),
            cell("c.cu", "hlsl", "usable", seconds=9),
        ]
        (scan,) = corpus.scan(records, MANIFEST, "o/r")
        return by_key(scan)["latency/cuda"]

    assert slow(31).body == slow(59).body
    assert slow(31).weight == 2
    listed = slow(31).body.partition("### Programs")[2]
    assert listed.index("b.cu") < listed.index("a.cu")


def test_a_file_checked_by_a_sample_of_its_kernels_is_slow_and_not_counted_as_translated():
    records = [
        cell("a.cu", "hlsl", "sampled", seconds=40),
        cell("b.cu", "hlsl", "usable"),
        cell("b.cu", "glsl", "usable"),
    ]
    (scan,) = corpus.scan(records, MANIFEST, "o/r")
    found = by_key(scan)
    assert set(found) == {"corpus/cuda", "latency/cuda"}
    body = found["corpus/cuda"].body
    assert "| To | Programs | Translate | A sample of kernels translates |" in body
    assert "| HLSL | 2 | 1 | 1 |" in body and "| GLSL | 1 | 1 | 0 |" in body
    assert "too large to translate whole" in found["latency/cuda"].body


def test_a_corpus_that_was_not_run_owns_no_issue():
    (scan,) = corpus.scan([], MANIFEST, "o/r")
    assert (scan.findings, scan.owned) == ([], ())


def test_the_first_file_with_a_cell_wins(tmp_path):
    for name, outcome in (("new", "usable"), ("old", "refused")):
        (tmp_path / name).write_text(json.dumps(cell("a.cu", "hlsl", outcome)) + "\n")
    (record,) = corpus.read([tmp_path / "new", tmp_path / "old"])
    assert record["outcome"] == "usable"


# --- Conformance


def test_each_conformance_case_with_a_changed_result_is_one_issue():
    tail = "strict|{}|vulkan1.1|{}"
    cells = {
        "g_mod|glsl|hlsl|" + tail.format("translated", "d3d12-warp"): "diverged",
        "g_mod|glsl|metal|" + tail.format("translated", "metal-apple"): "invalid",
        "g_mod|glsl|glsl|" + tail.format("translated", "opengl"): "preserved",
        "g_add|glsl|hlsl|" + tail.format("reference", "d3d12-warp"): "diverged",
        "g_rec|glsl|hlsl|" + tail.format("translated", "d3d12-warp"): "refused",
    }
    (scan,) = conformance.scan({k: {"outcome": v} for k, v in cells.items()}, "o/r")
    found = by_key(scan)
    assert set(found) == {"conformance", "conformance/g_mod"}
    issue = found["conformance/g_mod"]
    assert issue.title == "GLSL case `g_mod` changes meaning in HLSL and Metal"
    assert "priority:high" in issue.labels
    assert "--cases g_mod --targets hlsl --runtimes d3d12-warp" in issue.body
    assert "--cases g_mod --targets metal --runtimes metal-apple" in issue.body


def test_the_committed_scoreboards_can_be_read():
    boards = sorted((ROOT / conformance.SCOREBOARDS).glob("ci-*.json"))
    (scan,) = conformance.scan(conformance.read(boards), "o/r")
    for finding in scan.findings:
        if not finding.structural:
            case = finding.key.partition("/")[2]
            assert (ROOT / conformance.CASES / case).is_dir(), case


# --- Fuzzing


def test_a_fuzz_crash_carries_its_reproducer_and_is_never_closed_by_absence(tmp_path):
    signature = "metal:KeyError:parser.py:visit"
    (tmp_path / "findings").mkdir()
    (tmp_path / "findings" / "crash.metal").write_text("kernel void ``` f() {}\n")
    summary = {
        "seed": 7,
        "new": {signature: "crash.metal", "gone": "../../secret"},
        "importers": {"metal": {"newSignatures": [signature]}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (scan,) = fuzz.scan(*fuzz.read(tmp_path), "o/r")
    assert scan.owned == ()
    crash = next(f for f in scan.findings if "metal" in f.title)
    assert "kernel void ''' f() {}" in crash.body
    assert "--importers metal --seconds 300 --seed 7" in crash.body
    assert {"fuzz", "backend:metal", "priority:high"} <= set(crash.labels)
    missing = next(f for f in scan.findings if f is not crash)
    assert "The reproducer was not uploaded." in missing.body


# --- Scheduled runs


def run(number, conclusion):
    return {"id": number, "conclusion": conclusion}


def job(name, conclusion="failure", step=""):
    steps = [{"name": step, "conclusion": conclusion}] if step else []
    return {"name": name, "conclusion": conclusion, "steps": steps}


@pytest.fixture
def workflow(tmp_path):
    path = tmp_path / "nightly.yml"
    path.write_text("name: Nightly\non:\n  schedule:\n    - cron: '0 0 * * *'\n")
    (tmp_path / "push.yml").write_text("name: Push\non:\n  push:\n")
    return path


def scan_runs(path, history, jobs):
    (scan,) = runs.scan(
        [path], lambda name, count: history, lambda number: jobs[number], "o/r"
    )
    return scan


def test_triage_loads_without_the_planning_dependencies():
    subprocess.run(
        [sys.executable, "-S", "-m", "tools.tracker", "triage", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


def test_a_job_that_failed_twice_in_a_row_is_an_issue(workflow):
    assert runs.scheduled(workflow.parent) == [workflow]
    history = [run(3, "failure"), run(9, "cancelled"), run(2, "failure")]
    jobs = {
        3: [job("Parity", step="Run"), job("Once"), job("Nightly result")],
        2: [job("Parity", step="Run"), job("Fine", "success"), job("Nightly result")],
    }
    scan = scan_runs(workflow, history, jobs)
    (found,) = scan.findings
    assert found.title == "Nightly: the scheduled job Parity keeps failing on main"
    assert "in the step `Run`" in found.body
    assert scan.owned == (found.key,)


def failure_example(name, number, run_id, step="Prove native parity"):
    result = job(name, step=step)
    result.update(id=number, run_id=run_id, html_url="https://untrusted.invalid/job")
    result["steps"][0]["number"] = 16
    return result


def test_scheduled_native_failure_links_the_right_job_without_daily_edits(workflow):
    name = "MLX current-tree native parity (windows-latest, attention)"

    def failed(n, step="Prove native parity"):
        latest = failure_example(name, n * 10, n, step)
        latest["steps"].append(
            {"name": "Upload", "number": 17, "conclusion": "failure"}
        )
        history = [dict(run(n, "failure"), head_sha=f"{n:040x}"), run(n - 1, "failure")]
        return scan_runs(
            workflow, history, {n: [latest], n - 1: [job(name, step=step)]}
        )

    first = failed(3)
    (create,), _ = engine.plan([first], [])
    assert "https://github.com/o/r/actions/runs/3/job/30#step:16:1" in create.body
    assert "https://github.com/o/r/actions/runs/3#artifacts" in create.body
    assert f"{3:040x}" in create.body and "untrusted.invalid" not in create.body
    issues = engine.applied([], [(create, 1, 1)])
    assert engine.plan([failed(4)], issues) == ([], 0)
    (update,), _ = engine.plan([failed(5, "Compile")], issues)
    assert update.kind == "edit" and "/runs/5/job/50" in update.body
    assert "/runs/3/job/30" not in update.body


@pytest.mark.parametrize(
    "target,route", [("opengl", "GLSL"), ("directx", "HLSL"), ("metal", "Metal")]
)
@pytest.mark.parametrize(
    "group,module", [("fft", "fft_packages"), ("array", "gather_packages")]
)
def test_scheduled_mlx_failure_points_to_the_worker_without_guessing_a_shader(
    workflow, target, route, group, module
):
    demo = workflow.with_name("demo-project-testing.yml")
    demo.write_text(workflow.read_text())
    name = f"MLX upstream op tests ({target}, {group})"
    step = "Execute unchanged upstream op tests"

    def failed(n, path=demo, check=step):
        history = [dict(run(n, "failure"), head_sha=f"{n:040x}"), run(n - 1, "failure")]
        latest = failure_example(name, n * 10, n, check)
        latest["diagnostic"] = "--entry wrong /home/runner/private"
        return scan_runs(path, history, {n: [latest], n - 1: [job(name, step=check)]})

    (create,), _ = engine.plan([failed(3)], [])
    assert create.key == runs._key(demo, name)
    assert route in create.body and f"`{target}`" in create.body
    assert "CPU and native" in create.body and "Reproduce with" in create.body
    assert "`--seed`" in create.body and f"`--group {group}`" in create.body
    assert module in create.body
    assert "/runs/3/job/30#step:16:1" in create.body
    assert "--entry" not in create.body and "/home/runner" not in create.body
    issues = engine.applied([], [(create, 1, 1)])
    assert engine.plan([failed(4)], issues) == ([], 0)
    skipped = job(name, "success", step)
    skipped["steps"][0]["conclusion"] = "skipped"
    pending = scan_runs(demo, [run(5, "success")], {5: [skipped]})
    assert engine.plan([pending], issues) == ([], 0)
    passed = scan_runs(demo, [run(6, "success")], {6: [job(name, "success", step)]})
    (close,) = engine.plan([passed], issues)[0]
    assert (close.kind, close.number) == ("close", 1)
    assert module not in failed(3, path=workflow).findings[0].body
    assert module not in failed(3, check="Install tools").findings[0].body


def test_skipped_mlx_evidence_links_the_job_log_and_preserves_recovery(workflow):
    path = workflow.with_name("demo-project-testing.yml")
    path.write_text(workflow.read_text())
    name = "MLX upstream op tests (opengl, fft)"
    step = "Execute unchanged upstream op tests"
    upload = "Retain upstream op execution evidence"

    def failed(n, status="skipped", *, attempt=2, extra=(), change=None, metadata=None):
        latest = dict(
            run(n, "failure"),
            path=f".github/workflows/{path.name}",
            event="schedule",
            head_sha=f"{n:040x}",
            head_branch="main",
            run_attempt=attempt,
            status="completed",
        )
        row = failure_example(name, n * 10, n, step)
        row.update(
            head_sha=latest["head_sha"],
            head_branch="main",
            run_attempt=attempt,
            status="completed",
        )
        row.update(metadata or {})
        row["steps"][0]["status"] = "completed"
        if status:
            row["steps"].append(
                {
                    **dict(
                        name=upload, number=17, status="completed", conclusion=status
                    ),
                    **(change or {}),
                }
            )
        row["steps"].extend(extra)
        return scan_runs(
            path,
            [latest, run(n - 1, "failure")],
            {n: [row], n - 1: [job(name, step=step)]},
        )

    ordinary = failed(3, "success")
    (prior,), _ = engine.plan([ordinary], [])
    (create,), _ = engine.plan([failed(3)], [])
    assert (create.key, create.title, items_of(create.body)) == (
        prior.key,
        prior.title,
        items_of(prior.body),
    )
    assert "/runs/3/job/30#step:16:1" in create.body
    assert f"`{upload}` was skipped" in create.body and "job log" in create.body
    for absent in (
        "#artifacts",
        "evidence/evidence.json",
        "native.stderr",
        "--seed",
        "untrusted.invalid",
        "shutdown",
    ):
        assert absent not in create.body
    previous = engine.applied([], [(prior, 93, 1)])
    (update,), _ = engine.plan([failed(3)], previous)
    assert (update.kind, update.number, update.body) == ("edit", 93, create.body)
    issues = engine.applied([], [(create, 93, 1)])
    assert engine.plan([failed(4, attempt=1)], issues) == ([], 0)
    (change,), _ = engine.plan([ordinary], issues)
    assert (change.kind, change.number) == ("edit", 93) and "--seed" in change.body
    skipped = job(name, "success", step)
    skipped["steps"][0]["conclusion"] = "skipped"
    assert engine.plan(
        [scan_runs(path, [run(5, "success")], {5: [skipped]})], issues
    ) == ([], 0)
    complete = scan_runs(path, [run(6, "success")], {6: [job(name, "success", step)]})
    (close,), _ = engine.plan([complete], issues)
    assert (close.kind, close.number) == ("close", 93)
    for other in (
        failed(3, None),
        failed(3, "failure"),
        failed(3, "cancelled"),
        failed(3, metadata={"head_branch": "copy"}),
        failed(3, metadata={"run_attempt": 1}),
        failed(3, attempt=1, metadata={"run_attempt": True}),
        failed(3, extra=[dict(name=step, number=10, conclusion="success")]),
        failed(3, change={"number": 15}),
        failed(3, change={"status": "in_progress"}),
        failed(3, change={"name": "Upload other logs"}),
        failed(
            3,
            extra=[
                dict(name=upload, number=18, conclusion="success", status="completed")
            ],
        ),
    ):
        assert other.findings[0].body == prior.body


@pytest.mark.parametrize(
    "target,group",
    [("opengl", "compile"), ("directx", "autograd"), ("metal", "attention-2")],
)
def test_mlx_group_replays_use_the_run_seed_from_the_example_artifact(
    workflow, target, group
):
    demo = workflow.with_name("demo-project-testing.yml")
    job_name = f"MLX upstream op tests ({target}, {group})"
    step = "Execute unchanged upstream op tests"
    text = "\n".join(runs._mlx_guidance(demo, job_name, step))
    assert "run seed" in text and "test seed" in text
    assert "`evidence/evidence.json`" in text and "`--seed`" in text
    assert f"`--group {group}`" in text and "Reproduce with" not in text
    assert not runs._mlx_guidance(demo, job_name, "Install tools")
    assert not runs._mlx_guidance(demo, job_name.replace(group, "x --seed 1"), step)


@pytest.mark.parametrize(
    "group",
    [
        "attention",
        "attention-2",
        "attention-3",
        "attention-sweep-1",
        "attention-sweep-2",
        "attention-sweep-3",
    ],
)
def test_attention_reports_link_subtest_parameters_without_copying_output(
    workflow, group
):
    demo = workflow.with_name("demo-project-testing.yml")
    demo.write_text(workflow.read_text())
    name = f"MLX upstream op tests (directx, {group})"
    step = "Execute unchanged upstream op tests"
    history = [dict(run(3, "failure"), head_sha="f" * 40), run(2, "failure")]
    latest = failure_example(name, 30, 3, step)
    latest["diagnostic"] = "Failed subtest (shape=/private/path)"
    jobs = {3: [latest], 2: [job(name, step=step)]}
    (finding,) = scan_runs(demo, history, jobs).findings
    assert finding.key == runs._key(demo, name)
    assert "Failed subtest" in finding.body and "failedSubtests" in finding.body
    assert "`evidence/cpu/upstream.json`" in finding.body
    assert "`evidence/native/upstream.json`" in finding.body
    assert f"`--group {group}`" in finding.body and "`--seed`" in finding.body
    assert "/private/path" not in finding.body
    assert not runs._mlx_guidance(demo, name, "Install tools")
    other = name.replace(group, "attention-sweep-4")
    assert "failedSubtests" not in "".join(runs._mlx_guidance(demo, other, step))


@pytest.mark.parametrize(
    "change",
    [{"id": False}, {"id": 0}, {"id": "1"}, {"run_id": 31}, {"head_sha": "0" * 40}],
)
def test_invalid_job_links_do_not_hide_a_failure(workflow, change):
    failed = failure_example("Native", 97, 3) | change
    history = [dict(run(3, "failure"), head_sha="f" * 40), run(2, "failure")]
    (finding,) = scan_runs(
        workflow, history, {3: [failed], 2: [job("Native", step="Prove native parity")]}
    ).findings
    assert "Prove native parity" in finding.body
    assert "/actions/runs/" not in finding.body


def test_ambiguous_job_names_do_not_point_to_an_arbitrary_failure(workflow):
    jobs = [failure_example("Compile", n, 3) for n in (10, 11)]
    history = [dict(run(3, "failure"), head_sha="a" * 40), run(2, "failure")]
    (finding,) = scan_runs(workflow, history, {3: jobs, 2: jobs}).findings
    assert "/actions/runs/" not in finding.body


def test_missing_step_number_can_only_link_the_job(workflow):
    row = failure_example("Build", 25, 3)
    row["steps"][0]["number"] = "16:1) unexpected"
    history = [dict(run(3, "failure"), head_sha="a" * 40), run(2, "failure")]
    (finding,) = scan_runs(workflow, history, {3: [row], 2: [row]}).findings
    assert "https://github.com/o/r/actions/runs/3/job/25)" in finding.body
    assert "unexpected" not in finding.body and "#step:" not in finding.body


@pytest.mark.parametrize(
    "conclusions",
    [["success", "failure"], ["failure", "success"], ["failure"], []],
)
def test_one_failure_neither_files_nor_closes_an_issue(workflow, conclusions):
    history = [run(n, conclusion) for n, conclusion in enumerate(conclusions)]
    scan = scan_runs(workflow, history, {0: [job("Parity")], 1: []})
    assert (scan.findings, scan.owned) == ([], ())


@pytest.fixture
def failing_job(workflow):
    history = [run(2, "failure"), run(1, "failure")]
    scan = scan_runs(workflow, history, {n: [job("Parity")] for n in (1, 2)})
    (action,) = engine.plan([scan], [])[0]
    return engine.applied([], [(action, 1, 1)])


@pytest.mark.parametrize(
    "current",
    [
        [],
        [job("Other", "success")],
        [job("Parity", "skipped")],
        [job("Parity", "cancelled")],
        [job("Parity", "neutral")],
        [job("Parity", "success"), job("Parity", "skipped")],
    ],
)
def test_a_green_workflow_cannot_close_an_unmeasured_job(
    workflow, failing_job, current
):
    scan = scan_runs(workflow, [run(3, "success")], {3: current})
    assert engine.plan([scan], failing_job) == ([], 0)


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_a_job_that_recovers_closes_even_if_another_job_fails(
    workflow, failing_job, conclusion
):
    current = [job("Parity", "success"), job("Other", conclusion)]
    scan = scan_runs(workflow, [run(3, conclusion)], {3: current})
    (action,) = engine.plan([scan], failing_job)[0]
    assert (action.kind, action.number) == ("close", 1)


def test_different_failures_do_not_settle_a_job_that_still_fails(workflow, failing_job):
    history = [run(4, "failure"), run(3, "failure")]
    scan = scan_runs(workflow, history, {4: [job("Parity")], 3: [job("Other")]})
    assert engine.plan([scan], failing_job) == ([], 0)


@pytest.mark.parametrize("conclusion", ["cancelled", "neutral", "skipped"])
def test_a_run_without_a_result_cannot_settle_an_earlier_job(
    workflow, failing_job, conclusion
):
    scan = scan_runs(workflow, [run(3, conclusion)], {})
    assert engine.plan([scan], failing_job) == ([], 0)


def test_repeated_failures_keep_their_workflows_measured_commit(workflow):
    other = workflow.with_name("other.yml")
    other.write_text(workflow.read_text())
    scans = runs.scan(
        [workflow, other],
        lambda name, count: [dict(run(2, "failure"), head_sha=name), run(1, "failure")],
        lambda number: [job("Parity")],
        "o/r",
    )
    assert [(s.commit, s.findings[0].key.split("/")[1]) for s in scans] == [
        ("nightly.yml", "nightly"),
        ("other.yml", "other"),
    ]


@pytest.fixture
def matrix(workflow):
    workflow.write_text(workflow.read_text() + """
jobs:
  parity:
    name: Native checks (${{ matrix.os }}, ${{ matrix.group }})
    strategy:
      matrix:
        os: [linux, windows]
        group: [gemm-0, gemm-1, conv-0, conv-1, cuda-12, cuda-13]
""")
    return workflow


def repeat(path, current, previous=None):
    history = [run(3, "failure"), run(2, "failure")]
    return scan_runs(path, history, {3: current, 2: previous or current})


def test_repeated_job_failures_do_not_imply_the_same_step_failed(workflow):
    name = "Project porting (macOS)"
    first = [job(name, step="Compile")]
    second = [job(name, step="Validate")]
    (same,) = repeat(workflow, second).findings
    (mixed,) = repeat(workflow, second, first).findings
    assert (mixed.key, mixed.title) == (same.key, same.title)
    assert "in the step `Validate`" not in mixed.body
    assert "`Compile` and `Validate`" in mixed.body
    assert repeat(workflow, first, second).findings == [mixed]
    (incomplete,) = repeat(workflow, second, [job(name)]).findings
    assert incomplete.key == same.key
    assert "in the step `Validate`" not in incomplete.body
    assert items_of(incomplete.body) == items_of(same.body)
    assert "One run first failed in `Validate`" in incomplete.body
    assert "different steps" not in incomplete.body


@pytest.mark.parametrize("unknown_first", [False, True])
def test_a_missing_failure_step_cannot_erase_a_measured_one(workflow, unknown_first):
    name = "Translator native checks (ubuntu-latest)"
    step = "Validate binary32 arithmetic"
    failures = [[job(name, "timed_out")], [job(name, step=step)]]
    if unknown_first:
        failures.reverse()
    scan = repeat(workflow, *failures)
    (create,) = engine.plan([scan], [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    assert engine.plan([scan], issues) == ([], 0)
    assert len(items_of(create.body)) == 1
    assert runs.previous_steps(create.key, create.body) == items_of(create.body)

    retry = dict(run(4, "success"), run_attempt=2)
    passed = dict(job(name, "success", step), run_attempt=2)
    for result in ["skipped", "cancelled", "failure"]:
        partial = {**passed, "steps": [{"name": step, "conclusion": result}]}
        pending = scan_runs(workflow, [retry], {4: [partial]})
        assert engine.plan([pending], issues) == ([], 0)
    for steps in [[], [{"name": "Other", "conclusion": "success"}]]:
        pending = scan_runs(workflow, [retry], {4: [{**passed, "steps": steps}]})
        assert engine.plan([pending], issues) == ([], 0)
    cancelled = scan_runs(workflow, [run(4, "cancelled")], {})
    assert engine.plan([cancelled], issues) == ([], 0)
    recovered = scan_runs(workflow, [retry], {4: [passed]})
    (close,) = engine.plan([recovered], issues)[0]
    assert (close.kind, close.number) == ("close", 1)


def test_frontend_compilers_recover_only_after_their_own_samples_pass():
    path = ROOT / ".github/workflows/full-tests.yml"
    assert path in runs.scheduled(path.parent)
    nvcc, hipcc = "Native frontend (nvcc)", "Native frontend (hipcc)"
    samples = "Compile samples with hipcc"
    failed = [job(nvcc, step="Compile samples with nvcc"), job(hipcc, step=samples)]
    actions, _ = engine.plan([repeat(path, failed)], [])
    opened = engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])
    assert len(opened) == 2
    original = next(i for i in opened if hipcc in i.title)
    assert engine.plan([repeat(path, failed[::-1])], opened) == ([], 0)

    for step in ("Install hipcc 5.7.1", "Verify the compiler"):
        outage = repeat(path, [job(hipcc, step=step)])
        (edit,), _ = engine.plan([outage], opened)
        assert edit.kind == "edit" and edit.key == original.key
        assert items_of(original.body) < items_of(edit.body)
        issues = engine.applied(opened, [(edit, original.number, original.id)])
        recovered = job(hipcc, "success", step)
        skipped = {"name": samples, "conclusion": "skipped"}
        recovered["steps"].append(skipped)
        assert engine.plan([repeat(path, [recovered])], issues) == ([], 0)
        skipped["conclusion"] = "success"
        (closed,), _ = engine.plan([repeat(path, [recovered])], issues)
        assert closed.kind == "close" and closed.key == original.key


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_green_jobs_must_run_every_reported_step(workflow, mixed, legacy):
    name = "Native parity (windows, gemv)"
    current = [job(name, step="Prove GEMV")]
    previous = [job(name, step="Install")] if mixed else current
    scan = repeat(workflow, current, previous)
    (finding,) = scan.findings
    body = finding.body
    if legacy:
        # Reports from before the step marker still record their failed steps in the description.
        body = "".join(
            line
            for line in body.splitlines(keepends=True)
            if not line.startswith("<!-- crosstl-tracker items=")
        ).replace("\n", "\r\n")
    issue = issue_from(shard_report(1, finding, body=body))
    passed = job(name, "success", "Prove GEMV")
    if mixed:
        passed["steps"].append({"name": "Install", "conclusion": "success"})
    skipped = job(name, "success", "Install")
    skipped["steps"].append({"name": "Prove GEMV", "conclusion": "skipped"})
    duplicate = {**passed, "steps": passed["steps"] + skipped["steps"]}
    incomplete = [[job(name, "success")], [skipped], [passed, skipped], [duplicate]]
    if mixed:
        incomplete.append([job(name, "success", "Prove GEMV")])
    for jobs in incomplete:
        green = scan_runs(workflow, [run(4, "success")], {4: jobs})
        assert engine.plan([green], [issue]) == ([], 0)
    success = scan_runs(workflow, [run(4, "success")], {4: [passed]})
    (close,) = engine.plan([success], [issue])[0]
    assert (close.kind, close.number) == ("close", 1)


def test_a_different_failed_step_cannot_erase_a_missing_check(workflow):
    def failed(step):
        return repeat(workflow, [job("Parity", step=step)])

    initial = failed("Validate")
    (create,) = engine.plan([initial], [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    assert engine.plan([initial], issues) == ([], 0)
    later = failed("Install")
    (edit,) = engine.plan([later], issues)[0]
    assert edit.kind == "edit"
    assert len(items_of(edit.body)) == 2
    issues = engine.applied(issues, [(edit, 1, 1)])
    assert engine.plan([later], issues) == ([], 0)
    skipped = scan_runs(
        workflow, [run(4, "success")], {4: [job("Parity", "success", "Install")]}
    )
    assert engine.plan([skipped], issues) == ([], 0)


def test_scheduled_report_names_a_retained_step_without_counting_a_pass():
    workflow = ROOT / ".github/workflows/demo-project-testing.yml"
    name = "MLX Metal project porting (windows-latest)"
    gemm = "Prove current MLX GEMM native execution"
    fft = "Prove current MLX FFT Direct3D native-loader execution"
    copy = "Prove pinned MLX complex copy DirectX lowering"
    original = repeat(workflow, [job(name, step=gemm)])
    (create,), _ = engine.plan([original], [])
    issues = engine.applied([], [(create, 1, 1)])

    newer = job(name, step=fft)
    newer["steps"].append({"name": gemm, "conclusion": "skipped"})
    older = job(name, step=copy)
    older["steps"].append({"name": gemm, "conclusion": "success"})
    scan = repeat(workflow, [newer], [older])
    (edit,), _ = engine.plan([scan], issues)
    assert edit.kind == "edit" and edit.key == create.key
    assert f"- `{gemm}`" in edit.body
    assert f"- `{text.digest(name, gemm)}`" not in edit.body
    assert items_of(edit.body) == {
        text.digest(name, step) for step in (gemm, fft, copy)
    }
    updated = engine.applied(issues, [(edit, 1, 1)])
    assert engine.plan([scan], updated) == ([], 0)

    passed = job(name, "success", fft)
    passed["steps"].append({"name": copy, "conclusion": "success"})
    passed["steps"].append({"name": gemm, "conclusion": "skipped"})
    assert engine.plan([repeat(workflow, [passed])], updated) == ([], 0)
    passed["steps"][-1]["conclusion"] = "success"
    (close,), _ = engine.plan([repeat(workflow, [passed])], updated)
    assert close.kind == "close" and close.key == create.key


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "different job",
        "duplicate job",
        "duplicate step",
        "renamed",
        "reformatted",
        "abbreviated",
        "quoted",
    ],
)
def test_pending_names_need_one_matching_step_in_each_attempt(workflow, case):
    name = "Parity"
    step = {
        "reformatted": "Validate  binary32",
        "abbreviated": "Validate " * 30,
        "quoted": "Validate `binary32`",
    }.get(case, "Validate binary32")
    (create,), _ = engine.plan([repeat(workflow, [job(name, step=step)])], [])
    issues = engine.applied([], [(create, 1, 1)])
    current = job(name, step="Build")
    check = {"name": step, "conclusion": "skipped"}
    current["steps"].append(check)
    other = job(name, step="Build")
    previous = [other]
    if case == "different job":
        previous.append(job("Unrelated", "success", step))
    elif case == "duplicate job":
        other["steps"].append(check)
        previous.append(job(name, "success", step))
    elif case == "duplicate step":
        other["steps"].extend([check, check])
    elif case == "renamed":
        other["steps"].append({**check, "name": step + " v2"})
    elif case in ("reformatted", "abbreviated", "quoted"):
        other["steps"].append(check)
    (edit,), _ = engine.plan([repeat(workflow, [current], previous)], issues)
    assert f"- `{text.digest(name, step)}`" in edit.body
    assert step not in edit.body
    assert items_of(edit.body) == {text.digest(name, step), text.digest(name, "Build")}


def test_a_group_cannot_recover_with_a_missing_step_inventory(matrix):
    name = "Native checks (linux, gemm-0)"
    (finding,) = repeat(matrix, [job(name, step="Run")]).findings
    issue = issue_from(shard_report(1, finding, body=finding.body.splitlines()[0]))
    passed = scan_runs(matrix, [run(4, "success")], {4: [job(name, "success", "Run")]})
    assert engine.plan([passed], [issue]) == ([], 0)


def test_conflicting_failures_with_one_display_name_cannot_form_a_shard_issue(matrix):
    name = "Native checks (linux, gemm-0)"
    jobs = [job(name, step="Install"), job(name, step="Run")]
    assert not repeat(matrix, jobs, jobs[1:]).findings
    assert not repeat(matrix, list(reversed(jobs)), jobs[:1]).findings
    assert repeat(matrix, jobs[:1] * 2, jobs[:1]).findings


def test_group_only_the_same_shard_family_and_failing_step(matrix):
    names = [
        "Native checks (linux, gemm-0)",
        "Native checks (windows, gemm-1)",
        "Native checks (linux, gemm-1)",
        "Native checks (linux, conv-1)",
        "Native checks (linux, cuda-12)",
        "Native checks (linux, cuda-13)",
    ]
    current = [job(name, step="Run") for name in names]
    current[2] = job(names[2], step="Compile")
    scan = repeat(matrix, current)
    assert len(scan.findings) == 5
    combined = [f for f in scan.findings if len(items_of(f.body)) == 2]
    (gemm,) = combined
    assert all(name in gemm.body for name in names[:2])
    assert all(name not in gemm.body for name in names[2:])
    assert "gemm" in gemm.title and "Run" in gemm.title
    assert len({f.key for f in scan.findings}) == 5
    # Two numbered compiler versions retain their individual job keys.
    keys = {f.key for f in scan.findings}
    assert all(f"run/nightly/{text.digest(n)}" in keys for n in names[-2:])
    assert not repeat(matrix, current[:1], [job(names[0], step="Install")]).findings


def shard_report(number, finding, **changes):
    return {
        "number": number,
        "id": number,
        "state": "open",
        "title": finding.title,
        "body": finding.body,
        "labels": [{"name": name} for name in finding.labels],
        "user": {"login": "github-actions[bot]"},
        "comments": 0,
        "assignees": [],
        **changes,
    }


def test_group_reuses_the_oldest_unclaimed_report_of_the_same_steps(matrix):
    names = [
        f"Native checks ({os}, gemm-{index})"
        for os in ("linux", "windows")
        for index in range(2)
    ]
    scan = repeat(matrix, [job(name, step="Run") for name in names])
    (finding,) = scan.findings
    a, b, c, d = finding.previous
    issues = [
        issue_from(shard_report(4, a)),
        issue_from(shard_report(1, b, comments=1)),
        issue_from(shard_report(2, c, assignees=[{"login": "dev"}])),
        issue_from(shard_report(3, d)),
    ]
    actions, waiting = engine.plan([scan], issues, new=0)
    assert not waiting
    edit, close = actions
    assert (edit.kind, edit.number, edit.key) == ("edit", 3, finding.key)
    assert items_of(edit.body) == items_of(finding.body)
    assert (close.kind, close.number, close.reason) == ("close", 4, "duplicate")
    assert close.comment == "Duplicate of #3."
    state = engine.applied(issues, [(a, a.number, a.number) for a in actions])
    assert engine.plan([scan], state) == ([], 0)
    # The group was updated but retiring its duplicate was interrupted.
    partial = engine.applied(issues, [(edit, 3, 3)])
    assert engine.plan([scan], partial) == ([close], 0)


@pytest.mark.parametrize(
    "changes",
    [
        {"user": {"login": "contributor"}},
        {"sub_issues_summary": {"total": 1}},
        {"locked": True},
        {"state": "closed"},
        {"comments": None},
        {"assignees": None},
        {"labels": []},
    ],
)
def test_group_leaves_people_and_other_failures_alone(matrix, changes):
    a = "Native checks (linux, gemm-0)"
    b = "Native checks (linux, gemm-1)"
    scan = repeat(matrix, [job(a, step="Run"), job(b, step="Run")])
    (finding,) = scan.findings
    first, second = finding.previous
    different = second.body.replace("step `Run`", "step `Install`")
    assert different != second.body
    issues = [
        issue_from(shard_report(1, first, **changes)),
        issue_from(shard_report(2, second, body=different)),
    ]
    (action,) = engine.plan([scan], issues)[0]
    assert action.kind == "create"


@pytest.mark.parametrize(
    "claimed, changed, expected",
    [
        (1, {}, []),
        (2, {}, ["edit"]),
        (0, {"state": "closed"}, ["edit"]),
        (0, {"body": "changed key"}, ["edit"]),
        (0, {"id": 99}, ["edit"]),
        (0, {}, ["edit", "close"]),
    ],
)
def test_recheck_both_reports_before_migrating(matrix, claimed, changed, expected):
    a = "Native checks (linux, gemm-0)"
    b = "Native checks (windows, gemm-1)"
    scan = repeat(matrix, [job(a, step="Run"), job(b, step="Run")])
    (finding,) = scan.findings
    first, second = finding.previous
    saved = {1: shard_report(1, first, id=101), 2: shard_report(2, second)}
    written = []

    class Client:
        def managed(self):
            return [issue_from(item) for item in saved.values()]

        def issue(self, number):
            return {
                **saved[number],
                "comments": int(number == claimed),
                "parent_issue_url": "triaged",
                "labels": saved[number]["labels"] + [{"name": "triaged"}],
            }

        def apply(self, action):
            written.append(action.kind)
            if action.kind == "edit":
                saved[1].update(body=action.body, title=action.title)
                saved[1].update(changed)
            else:
                assert action.duplicate_of == (1, 101)
            return action.number, action.number

    engine.reconcile([scan], Client(), apply=True)
    assert written == expected


def test_grouped_issues_wait_for_each_job_to_execute_its_failed_step(matrix):
    a = "Native checks (linux, gemm-0)"
    b = "Native checks (windows, gemm-1)"
    both = [job(a, step="Run"), job(b, step="Run")]
    first = repeat(matrix, both)
    (create,) = engine.plan([first], [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    assert engine.plan([first], issues) == ([], 0)
    partial = repeat(matrix, [both[0]])
    (edit,) = engine.plan([partial], issues)[0]
    assert edit.kind == "edit"
    assert items_of(edit.body) == items_of(create.body)
    issues = engine.applied(issues, [(edit, 1, 1)])
    success = [run(4, "success")]
    one = job(a, "success", "Run")
    for other in (
        [],
        [job(b, "skipped")],
        [job(b, "success", "Install")],
        [job(b, "success", "Run"), job(b, "success", "Install")],
    ):
        scan = scan_runs(matrix, success, {4: [one, *other]})
        assert engine.plan([scan], issues) == ([], 0)
    scan = scan_runs(matrix, success, {4: [one, job(b, "success", "Run")]})
    (close,) = engine.plan([scan], issues)[0]
    assert (close.kind, close.number) == ("close", 1)


def test_repository_gemm_shards_share_an_issue_across_platforms():
    path = ROOT / ".github/workflows/demo-project-testing.yml"
    family = "MLX current-tree GEMM and convolution native parity"
    jobs = [
        job(f"{family} ({platform}-latest, gemm-masked-{part})", step="Check")
        for platform in ("ubuntu", "windows")
        for part in range(13)
    ]
    (finding,) = repeat(path, jobs).findings
    assert len(items_of(finding.body)) == 26
    assert "gemm-masked" in finding.title


def test_upstream_blas_groups_share_a_translation_report_per_target():
    path = ROOT / ".github/workflows/demo-project-testing.yml"
    step = "Translate the upstream BLAS matrix kernels"
    groups = (
        "blas",
        "blas-wide",
        "blas-gather",
        "blas-gather-blocks",
        "blas-gather-quantized",
        "blas-masked",
    )
    names = {
        target: [f"MLX upstream op tests ({target}, {group})" for group in groups]
        for target in ("opengl", "directx")
    }
    failed = [job(name, step=step) for entries in names.values() for name in entries]
    scan = repeat(path, failed)
    assert len(scan.findings) == 2
    for target, members in names.items():
        (finding,) = (f for f in scan.findings if members[0] in f.body)
        assert target in finding.title
        assert items_of(finding.body) == {text.digest(name, step) for name in members}
        assert all(name in finding.body for name in members)
        assert all(
            name not in finding.body
            for name in names["directx" if target == "opengl" else "opengl"]
        )


@pytest.fixture
def target_groups(workflow):
    workflow.write_text(workflow.read_text() + """
jobs:
  upstream:
    name: Upstream (${{ matrix.target }}, ${{ matrix.group }})
    strategy:
      matrix:
        target: [opengl, directx]
        group: [blas, blas-wide, blas2, fft, torch-a, torch-b]
    steps:
      - name: Translate
        if: startsWith(matrix.group, 'blas')
      - name: Install Torch
        if: startsWith(matrix.group, 'torch-')
      - name: Run
""")
    return workflow


def test_target_groups_only_combine_their_declared_shared_step(target_groups):
    a, b = ("Upstream (opengl, blas)", "Upstream (opengl, blas-wide)")
    failed = [job(a, step="Translate"), job(b, step="Translate")]
    (finding,) = repeat(target_groups, failed).findings
    assert len(items_of(finding.body)) == 2
    for names, step in (
        ((a, b), "Run"),
        (("Upstream (opengl, blas2)", "Upstream (opengl, fft)"), "Translate"),
        (("Upstream (opengl, torch-a)", "Upstream (opengl, torch-b)"), "Install Torch"),
        (("Upstream (unknown, blas)", "Upstream (unknown, blas-wide)"), "Translate"),
    ):
        distinct = repeat(target_groups, [job(n, step=step) for n in names])
        assert {f.key for f in distinct.findings} == {
            f"run/nightly/{text.digest(n)}" for n in names
        }
    mixed = repeat(target_groups, failed, [job(a, step="Run"), failed[1]])
    assert len(mixed.findings) == 2
    assert any(f.key == f"run/nightly/{text.digest(a)}" for f in mixed.findings)


def test_target_groups_recognize_old_and_step_marked_job_reports(target_groups):
    a, b = ("Upstream (opengl, blas)", "Upstream (opengl, blas-wide)")
    step = "Translate"
    old = runs._finding(target_groups, a, step, "o/r", legacy=True)
    current = runs._finding(target_groups, b, step, "o/r")
    issues = [issue_from(shard_report(1, old)), issue_from(shard_report(2, current))]
    scan = repeat(target_groups, [job(a, step=step), job(b, step=step)])
    actions, waiting = engine.plan([scan], issues, new=0)
    assert not waiting
    edit, close = actions
    assert (edit.kind, edit.number, close.reason, close.number) == (
        "edit",
        1,
        "duplicate",
        2,
    )
    state = engine.applied(
        issues, [(action, action.number, action.number) for action in actions]
    )
    assert engine.plan([scan], state) == ([], 0)
    passed = [job(a, "success", step), job(b, "success", "Run")]
    green = scan_runs(target_groups, [run(4, "success")], {4: passed})
    assert engine.plan([green], state) == ([], 0)
    passed[1] = job(b, "success", step)
    complete = scan_runs(target_groups, [run(5, "success")], {5: passed})
    assert [a.number for a in engine.plan([complete], state)[0]] == [1]


def test_one_trace_per_group_keeps_the_step_checks_and_migration_guards(target_groups):
    names = ["Upstream (opengl, blas)", "Upstream (opengl, blas-wide)"]
    failed = [failure_example(n, i, 4, "Translate") for i, n in enumerate(names, 10)]
    history = [dict(run(4, "failure"), head_sha="a" * 40), run(3, "failure")]
    scan = scan_runs(target_groups, history, {4: failed[::-1], 3: failed})
    (finding,) = scan.findings
    assert finding.body.count("[Example failure]") == 1
    assert "/runs/4/job/10#step:16:1" in finding.body
    assert items_of(finding.body) == {text.digest(n, "Translate") for n in names}

    # Existing individual issues can predate the matrix grouping.
    old = []
    for n, row in enumerate(failed, 1):
        example = runs._examples(history[0], [row], "o/r")[row["name"]]
        report = runs._finding(
            target_groups, row["name"], "Translate", "o/r", example=example
        )
        old.append(shard_report(n, report))
    actions, waiting = engine.plan([scan], list(map(issue_from, old)), new=0)
    assert not waiting
    assert [(a.kind, a.number) for a in actions] == [("edit", 1), ("close", 2)]
    second = old[1]
    for changed in (
        second["body"] + "\nReviewed.",
        second["body"].replace("/o/r/actions/runs/", "/other/r/actions/runs/"),
    ):
        kept, _ = engine.plan(
            [scan], [issue_from(old[0]), issue_from(second | {"body": changed})]
        )
        assert [(a.kind, a.number) for a in kept] == [("edit", 1)]
    # Even a valid change of example between planning and writing blocks retirement.
    altered = second | {"body": second["body"].replace("/job/11", "/job/12")}
    assert not engine._untouched(issue_from(altered), issue_from(second))


# --- Wording shared by every source


def test_every_path_an_issue_points_to_exists():
    paths = {path for pair in text.IMPORTERS.values() for path in pair}
    paths |= {*text.GENERATORS.values(), text.GENERATOR_TESTS}
    paths |= {
        str(corpus.MANIFEST),
        str(conformance.SCOREBOARDS),
        str(conformance.CASES),
        "tests/conformance/cases.py",
        "tests/conformance/corpus/budgets.json",
        "tests/test_backend/test_importer_fuzz_findings.py",
    }
    assert [path for path in sorted(paths) if not (ROOT / path).exists()] == []
    assert set(text.IMPORTERS) == set(runner.INPUT_BACKENDS)
    # OpenCL C has a generator that no coverage row measures yet.
    assert set(text.GENERATORS) == {*runner.OUTPUT_BACKENDS, "opencl"}


@pytest.mark.parametrize(
    "said,expected",
    [
        (undeclared("f"), "function 'f' is not declared"),
        (
            "project.translate.x: XRefused: Rust cannot lower 2 constructs: no pointer; no matrix (target rust)"
            " [project.translate.x]",
            "no pointer",
        ),
        ("probe.mojo:15:42: error: no such name", "no such name"),
        ("probe.cu(3): error: no such name", "no such name"),
        ("ERROR: probe.frag:3: no such name", "no such name"),
        ("ERROR: 0:3: no such name", "no such name"),
        ("error[E0277]: the bound is not met", "the bound is not met"),
        ("", ""),
    ],
)
def test_a_message_is_the_reason_alone(said, expected):
    assert text.message(said) == expected


def test_a_pattern_has_no_name_or_number_of_its_program():
    first = "the unsized resource array textures is indexed in main at 12 with 'i'"
    second = "the unsized resource array maps is indexed in shade at 7 with 'index'"
    assert text.pattern(first) == text.pattern(second)
    assert text.pattern("the triangle's vertex") == "the triangle's vertex"


def test_a_diagnostic_cannot_notify_a_user_or_break_out_of_its_block():
    assert text.code("@gl_Position in `main`") == "`@gl_Position in 'main'`"
    assert text.fence("a\n```\nb").count("```") == 2


def test_a_body_fits_what_github_accepts():
    long = text.body(["<!-- m -->"], [["x" * 50] * 5_000, ["last"]], "o/r", "done")
    assert len(long) <= text.BODY_LIMIT + 100
    assert long.startswith("<!-- m -->\n")
    assert "comments `/take`" in long or "Comment `/take`" in long


def test_every_label_a_source_applies_is_declared(matrix_report):
    # GitHub creates a missing label when an issue is given it, and the next sync deletes it again.
    records = [cell("a.cu", "hlsl", message="x"), cell("b.cu", "essl", "timeout")]
    boards = sorted((ROOT / conformance.SCOREBOARDS).glob("ci-*.json"))
    scans = [
        *coverage.scan(matrix_report, "o/r"),
        *corpus.scan(records, MANIFEST, "o/r"),
        *conformance.scan(conformance.read(boards), "o/r"),
        *fuzz.scan({"importers": {}}, {"s": ""}, "o/r"),
    ]
    used = {label for scan in scans for f in scan.findings for label in f.labels}
    used |= {text.backend_label(name) for name in (*text.IMPORTERS, "essl", "crossgl")}
    assert used <= DECLARED
    assert causes.FEATURE not in "".join(f.title for f in scans[0].findings)
