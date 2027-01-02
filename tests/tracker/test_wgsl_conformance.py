"""A WGSL checker disagreement is neither a translator failure nor a recovery."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.model import items_of

from .test_check_reports import compiled, passed, rows
from .test_conformance import created, scan

CASE = "h_matrix_orientation"
KEY = f"conformance/{CASE}"
SHADER = f"/run dir/wgsl/translated/{CASE}/wgsl/translated/shader.wgsl"


def pair(*, accepted=False):
    folder = f"/run dir/reference/{CASE}/hlsl/reference"
    dxil = f"{folder}/strict/shader.dxil"
    source = compiled(
        passed(
            "reference",
            case=CASE,
            language="hlsl",
            target="hlsl",
            rule="matrix constructors",
            host="Linux",
            validation=[
                dict(command=cmd, status="accepted", returncode=0, log="")
                for cmd in (
                    [
                        "dxc",
                        f"{folder}/shader.hlsl",
                        "-T",
                        "cs_6_6",
                        "-E",
                        "main",
                        "-HV",
                        "2021",
                        "-Fo",
                        dxil,
                        "-Gis",
                    ],
                    ["dxc", "-dumpbin", dxil],
                )
            ],
        )
    )
    source["runtime"] = "compile-only@linux"
    checks = [
        (["naga", SHADER], f"error: cannot cast\n  ┌─ {SHADER}:69:49"),
        (
            ["node", "/src/tools/coverage/webgpu/tint.mjs", "/npm/webgpu", SHADER],
            f"{SHADER}:69:37: error: no matching constructor",
        ),
    ]
    return source, dict(
        source,
        target="wgsl",
        route="translated",
        artifactSHA256="e" * 64 if accepted else "d" * 64,
        translation={"status": "translated"},
        outcome="compiled-only" if accepted else "invalid",
        validation=[
            dict(
                command=cmd,
                status="accepted" if accepted else "rejected",
                returncode=0 if accepted else 1,
                log="" if accepted else diagnostic,
            )
            for cmd, diagnostic in checks
        ],
    )


def test_wgsl_live_artifact_deduplicates_and_requires_two_passes_on_the_same_input(
    tmp_path,
):
    source, invalid = pair()
    folder = tmp_path / "conformance-ci-linux-x86_64"
    folder.mkdir()
    rows(folder / "reference", [source])
    checks = tmp_path / "conformance-ci-wgsl"
    checks.mkdir()
    rows(checks / "translated", [invalid])
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=False)
    (measured,) = cli._conformance(args)
    report, parent = measured.findings
    assert (report.key, parent.key) == (KEY, "conformance")
    assert items_of(report.body) == items_of(parent.body)
    assert "strict | compiled-only |" in report.body
    assert "strict | invalid | compiled-only |" in parent.body
    assert "cannot cast" in report.body and "device execution" in report.body
    assert "--targets hlsl --runtimes none --reference" in report.body
    assert "--targets wgsl --runtimes none" in report.body
    history = created(measured)
    assert engine.plan([scan(invalid, source)], history) == ([], 0)
    _, clean = pair(accepted=True)
    stale = [dict(row, inputSHA256="f" * 64) for row in (source, clean)]
    for partial in (scan(source), scan(clean), scan(*stale)):
        assert engine.plan([partial], history) == ([], 0)
    actions, deferred = engine.plan([scan(source, clean)], history)
    assert not deferred and [a.kind for a in actions] == ["close", "close"]
    # A second, contradictory file blocks this route even if the first was complete.
    rows(folder / "translated", [clean])
    args.allow_partial = True
    assert engine.plan(cli._conformance(args), history) == ([], 0)


@pytest.mark.parametrize("accepted", [False, True])
def test_partial_or_contradictory_compilation_is_not_evidence(accepted):
    history = created(scan(*pair()))
    source, target = pair(accepted=accepted)
    other = pair(accepted=not accepted)[1]
    naga, tint = target["validation"]
    for broken in (
        dict(source, sourceSHA256="0" * 64, artifactSHA256="0" * 64),
        dict(source, inputSHA256="e" * 64),
        dict(source, constantsSHA256="c" * 64),
        dict(source, validation=source["validation"][:1]),
        dict(source, host="Darwin"),
        dict(source, outcome="invalid"),
        dict(source, rule="other"),
        dict(
            source,
            validation=[
                dict(source["validation"][0], command=["no-dxc"]),
                source["validation"][1],
            ],
        ),
        None,
    ):
        measured = scan(target, *([broken] if broken else []))
        assert not measured.findings and not measured.observed
        assert engine.plan([measured], history) == ([], 0)
    for fields in (
        dict(outcome=other["outcome"]),
        dict(outcome="unavailable"),
        dict(outcome="refused", translation={"status": "refused"}),
        dict(artifactSHA256=""),
        dict(artifactSHA256=[]),
        dict(translation=None),
        dict(translation={"status": "reference"}),
        dict(numericalMatch=True),
        dict(execution={"status": "executed"}),
        dict(runtime="webgpu"),
        dict(config="relaxed"),
        dict(validation=[naga]),
        dict(validation=[naga, naga]),
        dict(validation=[naga, other["validation"][1]]),
        dict(validation=[naga, dict(tint, returncode=False)]),
        dict(validation=[dict(naga, status="timeout"), tint]),
        dict(
            validation=[
                dict(naga, command=["naga", SHADER.replace(CASE, "other")]),
                tint,
            ]
        ),
        dict(
            validation=[
                naga,
                dict(tint, command=["node", "other.mjs", "/npm/webgpu", SHADER]),
            ]
        ),
    ):
        measured = scan(source, dict(target, **fields))
        assert not measured.findings and not measured.observed
        assert engine.plan([measured], history) == ([], 0)


@pytest.mark.parametrize("index", [0, 1])
def test_wgsl_tool_setup_failures_do_not_create_shader_findings(index):
    source, target = pair()
    broken = deepcopy(target)
    broken["validation"][index]["log"] = "error: could not load the compiler"
    assert not scan(source, broken).findings
    assert scan(source, target).findings


def test_wgsl_recovery_cannot_erase_a_separate_runtime_failure():
    source, invalid = pair()
    runtime = passed(case=CASE, language="hlsl", outcome="diverged")
    report, overview = scan(source, invalid, runtime).findings
    assert len(items_of(report.body)) == len(items_of(overview.body)) == 2
    history = created(scan(source, invalid, runtime))
    _, good = pair(accepted=True)
    clean = scan(source, good)
    assert engine.plan([clean], history) == ([], 0)
    edits, deferred = engine.plan([scan(source, good, runtime)], history)
    assert not deferred and [a.kind for a in edits] == ["edit", "edit"]
    remaining = items_of(scan(runtime).findings[0].body)
    assert all(items_of(a.body) == remaining for a in edits)
    good["validation"][0]["log"] = "error: contradictory status"
    assert engine.plan([scan(source, good)], history) == ([], 0)
