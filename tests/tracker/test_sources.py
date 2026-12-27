"""What each measurement becomes: the findings of :mod:`tools.tracker.sources`."""

import json
from pathlib import Path

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report
from tools.coverage import causes, execution, runner
from tools.labels import load as load_labels
from tools.tracker import engine, text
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


def test_output_the_reference_tool_accepts_but_that_computes_something_else_is_urgent():
    detail = (
        "on vulkan-lavapipe as SPIR-V from glslangValidator and rust-gpu, the translation computes different"
        " results from the native probe"
    )
    assert coverage._silent({"detail": detail})
    assert not coverage._silent({"detail": "probe.rs:3:4: error: no"})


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
    assert items_of(finding.body) >= {f"mojo/wgsl/{bump}"}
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
    assert "slice:ours" not in scan.unmeasured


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
    (scan,) = conformance.scan(cells, "o/r")
    found = by_key(scan)
    assert set(found) == {"conformance", "conformance/g_mod"}
    issue = found["conformance/g_mod"]
    assert issue.title == "GLSL case `g_mod` changes meaning in HLSL and Metal"
    assert "priority:high" in issue.labels
    assert "--cases g_mod --targets hlsl,metal" in issue.body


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
    assert scan.owned == ("run/nightly/",)


@pytest.mark.parametrize(
    "conclusions,owned",
    [
        (["success", "failure"], ("run/nightly/",)),
        # The first failure after a success, or a history of one run, decides nothing.
        (["failure", "success"], ()),
        (["failure"], ()),
        ([], ()),
    ],
)
def test_one_failure_neither_files_nor_closes_an_issue(workflow, conclusions, owned):
    history = [run(n, conclusion) for n, conclusion in enumerate(conclusions)]
    scan = scan_runs(workflow, history, {0: [job("Parity")], 1: []})
    assert (scan.findings, scan.owned) == ([], owned)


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
