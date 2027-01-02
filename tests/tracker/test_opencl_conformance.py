"""OpenCL C compiler findings require an independent matching Metal device result."""

from types import SimpleNamespace

import pytest

from tests.conformance import opencl
from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.model import items_of

from .test_check_reports import compiled, passed, rows
from .test_conformance import created, scan

CASE = "m_half_round"
KEY = f"conformance/{CASE}"
PATH = f"/run dir/{CASE}/opencl/translated/shader.cl"


def pair(accepted=False, path=PATH):
    source = passed(
        "reference",
        case=CASE,
        rule="half rounding",
        host="Darwin",
        comparison={"n": 512, "mismatches": 0},
    )
    control = dict(
        command=list(opencl._command("-")),
        sourceSHA256=opencl._CONTROL_SHA,
        status="accepted",
        returncode=0,
        log="",
    )
    shader = dict(
        command=list(opencl._command(path)),
        status="accepted" if accepted else "rejected",
        returncode=0 if accepted else 1,
        log=(
            ""
            if accepted
            else f"{path}:5:28: error: casting to type 'half' is not allowed\n"
        ),
    )
    return source, dict(
        compiled(source),
        target="opencl",
        host="Linux",
        runtime="compile-only@linux",
        route="translated",
        artifactSHA256=("e" if accepted else "d") * 64,
        translation={
            "status": "translated",
            "sourceOptions": {"threadgroup_size": [64, 1, 1]},
        },
        outcome="compiled-only" if accepted else "invalid",
        validation=[control, shader],
    )


def test_opencl_half_report_uses_both_artifacts_and_stable_locations(tmp_path):
    source, target = pair()
    mac = tmp_path / "conformance-ci-darwin-arm64"
    linux = tmp_path / "conformance-ci-opencl"
    mac.mkdir()
    linux.mkdir()
    rows(mac / "reference", [source])
    rows(linux / "translated", [target])
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=False)
    (measured,) = cli._conformance(args)
    case, parent = measured.findings
    assert (case.key, parent.key) == (KEY, "conformance")
    assert items_of(case.body) == items_of(parent.body)
    assert "backend:opencl" in case.labels and "backend:metal" in case.labels
    assert "strict | preserved |" in case.body
    assert "strict | invalid | preserved |" in parent.body
    assert "shader.cl:5:28: error: casting" in case.body and "/run dir" not in case.body
    assert "--targets metal --runtimes metal-apple --reference" in case.body
    assert "--targets opencl --runtimes none" in case.body
    assert "compile-only@linux" in case.body and not case.direct_evidence
    history = created(measured)
    assert engine.plan([scan(*pair(path="/other" + PATH))], history) == ([], 0)
    clean = pair(True)
    assert engine.plan(
        [scan(*(dict(r, inputSHA256="f" * 64) for r in clean))], history
    ) == ([], 0)
    actions, deferred = engine.plan([scan(*clean)], history)
    assert not deferred and {(a.kind, a.key) for a in actions} == {
        ("close", KEY),
        ("close", "conformance"),
    }


@pytest.mark.parametrize("accepted", [False, True])
def test_opencl_needs_preserved_metal_and_the_matching_compiler_and_control(accepted):
    history = created(scan(*pair()))
    source, target = pair(accepted)
    control, shader = target["validation"]

    def inconclusive(*records):
        measured = scan(*records)
        assert not measured.findings and not measured.observed
        assert engine.plan([measured], history) == ([], 0)

    inconclusive(source)
    inconclusive(target)
    for fields in (
        dict(outcome="diverged"),
        dict(host="Linux"),
        dict(runtime="compile-only@darwin"),
        dict(inputSHA256="f" * 64),
        dict(sourceSHA256="e" * 64),
        dict(comparison={"n": 1, "mismatches": 0}),
        dict(outputGuardIntact=False),
        dict(execution={}),
        dict(validation=[]),
        dict(rule="other"),
    ):
        inconclusive(dict(source, **fields), target)
    for fields in (
        dict(outcome=pair(not accepted)[1]["outcome"]),
        dict(outcome="unavailable"),
        dict(artifactSHA256=""),
        dict(artifactSHA256=source["artifactSHA256"]),
        dict(translation={"status": "translated"}),
        dict(runtime="metal-apple"),
        dict(config="relaxed"),
        dict(execution={"status": "executed"}),
        dict(comparison={"mismatches": 0}),
        dict(validation=[control]),
        dict(validation=[shader]),
        dict(validation=[dict(control, sourceSHA256="e" * 64), shader]),
        dict(validation=[dict(control, status="rejected", returncode=1), shader]),
        dict(validation=[dict(control, log="error: no half"), shader]),
        dict(validation=[control, dict(shader, returncode=False)]),
        dict(validation=[control, dict(shader, status="unavailable")]),
        dict(validation=[control, dict(shader, command=["clang-18", PATH])]),
        dict(validation=[control, dict(shader, log="error: failed to load compiler")]),
        dict(
            validation=[
                control,
                dict(shader, log=f"/another.cl:5:2: error: wrong file"),
            ]
        ),
        dict(
            validation=pair(accepted, PATH.replace(CASE, "m_half_div"))[1]["validation"]
        ),
    ):
        inconclusive(source, dict(target, **fields))


def test_opencl_pass_cannot_retire_a_runtime_failure():
    runtime = passed(case=CASE, outcome="diverged")
    history = created(scan(*pair(), runtime))
    assert engine.plan([scan(*pair(True))], history) == ([], 0)
    edits, deferred = engine.plan([scan(*pair(True), runtime)], history)
    assert not deferred and [a.kind for a in edits] == ["edit", "edit"]
    remaining = items_of(scan(runtime).findings[0].body)
    assert all(items_of(a.body) == remaining for a in edits)
