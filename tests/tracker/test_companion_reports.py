"""A supported original can lose its required draw or workgroup exchange before dispatch."""

from copy import deepcopy

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report
from tools.coverage import report
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage, probes

_GL = "opengl-llvmpipe"
_ES = "opengles-llvmpipe"
_BROWSER = "webgl2-swiftshader"
_GRADIENT = "the gradient probe did not translate"
_PROJECTION = "projected fragment did not translate"
_EXCHANGE = "the fence exchange did not translate"
_CRASH = "TypeError: unexpected positional argument"
_REJECTION = "ERROR: 0:19: 'unknown_name' : undeclared identifier"
_TIMEOUT = "glslangValidator timed out after 60 s"


def _row(language, direction, message):
    gradient = language == "glsl"
    feature = dict(
        category="function",
        name="textureProjOffset" if gradient else "memoryBarrierShared",
        group="texture-functions" if gradient else "shader-memory-control-functions",
        outcome="supported",
        unrun=[message],
    )
    if gradient:
        # The original storage shader still links even when its gradient failed.
        feature["linked"] = _GL
    row = backend_row(language, direction, [feature])
    row.update(validator="glslangValidator", executes=True, executed=0)
    return row


def _cell(source, target, message):
    row = _row("glsl", "output", message)
    item = row["features"][0]
    del item["linked"], item["group"]
    if source == "webgl":
        item.update(category="operator", name="integer-arithmetic")
    row.update(source=source, target=target)
    return row


def _open(finding):
    return Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)


def _ran(entry, runtime, *, conflict=False):
    entry.update(executed=1, executions={runtime: 1}, runtime=runtime)
    feature = entry["features"][0]
    feature.update(runtime=runtime)
    if not conflict:
        feature.pop("unrun")


@pytest.mark.parametrize(
    "language,device,header", [("glsl", _GL, _GRADIENT), ("gles", _ES, _EXCHANGE)]
)
def test_both_companions_need_a_comparison_to_recover(language, device, header):
    data = coverage_report(
        *(
            _row(language, direction, f"{header}\n{_CRASH}")
            for direction in ("input", "output")
        )
    )
    (finding,) = probes.rows(data, "o/r").findings
    assert finding.key == f"probe/{language}/runtime/{device}"
    assert _CRASH in finding.body and f"--execute --runtimes {device}" in finding.body
    name = data["backends"][0]["features"][0]["name"]
    assert items_of(finding.body) == {
        f"runtime/{device}/{language}/{d}/function/{name}" for d in ("input", "output")
    }
    assert "--direction input" in finding.body and "--direction output" in finding.body
    existing = [_open(finding)]

    def plan(d):
        return engine.plan([probes.rows(d, "o/r")], existing)

    assert plan(data) == ([], 0)
    _ran(data["backends"][0], device)
    (edit,), deferred = plan(data)
    assert edit.kind == "edit" and not deferred and edit.key == finding.key
    assert items_of(edit.body) == {
        f"runtime/{device}/{language}/output/function/{name}"
    }
    clean = deepcopy(data)
    _ran(clean["backends"][1], device)
    unknown = data["backends"][1]
    for outcome in ["supported", "refused", "untested"]:
        partial = deepcopy(data)
        partial["backends"][1]["features"][0].update(outcome=outcome, unrun=[])
        assert plan(partial) == ([], 0)
    _ran(unknown, device, conflict=True)
    assert plan(data) == ([], 0)
    unknown["features"][0]["unrun"] = [
        f"{header}\ncrossgl.translate.unsupported: expected refusal"
    ]
    assert plan(data) == ([], 0)
    (closed,), deferred = plan(clean)
    assert closed.kind == "close" and not deferred


@pytest.mark.parametrize("detail", [_CRASH, _REJECTION, _TIMEOUT])
def test_distinct_matrix_companions_keep_their_backend_and_actual_runtime(detail):
    gradient = (
        _GRADIENT if detail == _CRASH else "the translated gradient failed validation"
    )
    projection = (
        _PROJECTION if detail == _CRASH else "translated projection failed validation"
    )
    data = coverage_report(_row("glsl", "input", f"{gradient}\n{detail}"))
    data.update(commit="a" * 40, matrix=dict(commit="b" * 40))
    data["pairs"] = [
        _cell("glsl", "gles", f"{gradient}\n{detail}"),
        _cell("gles", "glsl", f"{gradient}\n{detail}"),
        *(_cell("webgl", t, f"{projection}\n{detail}") for t in ("glsl", "gles")),
    ]
    old = deepcopy(data)

    def plans(d):
        return coverage.scan(report.loads(report.dumps(d)), "o/r", published=True)

    findings = {f.key: f for scan in plans(data) for f in scan.findings}
    assert data == old and len(findings) == 5
    for row in data["pairs"]:
        source, target = row["source"], row["target"]
        devices = {"glsl": _GL, "gles": _ES, "webgl": _BROWSER}
        runtime = f"{devices[source]}-to-{devices[target]}"
        item = row["features"][0]
        f = findings[f"pair-check/{target}/runtime/{runtime}"]
        assert items_of(f.body) == {
            f"runtime/{runtime}/{source}/{target}/{item['category']}/{item['name']}"
        }
        assert detail in f.body and f"--execute --runtimes {runtime}" in f.body
        _ran(row, runtime)
    existing = [
        Issue(n, f.key, "open", f.title, f.body, f.labels)
        for n, f in enumerate(findings.values(), 1)
    ]
    assert engine.plan(plans(old), existing) == ([], 0)
    actions, deferred = engine.plan(plans(data), existing)
    assert not deferred and len(actions) == 4
    assert all(a.kind == "close" and a.key.startswith("pair-check/") for a in actions)


@pytest.mark.parametrize(
    "fields",
    [
        {
            "unrun": [
                _GRADIENT + "\ncrossgl.translate.unsupported: TypeError: unsupported"
            ]
        },
        {"unrun": [_GRADIENT + "\nnot an exception"]},
        {"unrun": ["the native gradient failed validation\n" + _REJECTION]},
        {"unrun": ["the translated gradient failed validation\n"]},
        {"unrun": [_GRADIENT + "\n" + _CRASH, "not selected"]},
        {"unrun": [_PROJECTION + "\n" + _CRASH]},
        {"name": "sin"},
        {"category": "compute"},
        {"group": "other"},
        {"validator": "unknown"},
        {"rejected": "another failure"},
        {"runtime": _GL},
        {"runtime_failures": {_GL: "timeout"}},
        {"outcome": "refused"},
    ],
)
def test_reject_unattributed_or_conflicting_companion_evidence(fields):
    row = _row("glsl", "input", _GRADIENT + "\n" + _CRASH)
    row["features"][0].update(fields)
    assert not probes.rows(coverage_report(row), "o/r").findings


def test_companion_from_unselected_runtime_or_an_unrelated_projection_is_not_reported():
    row = _row("glsl", "input", f"{_GRADIENT}\n{_CRASH}")
    row.pop("executed")
    assert not probes.rows(coverage_report(row), "o/r").findings
    data = coverage_report()
    data["pairs"] = [
        _cell("glsl", "hlsl", f"{_GRADIENT}\n{_CRASH}"),
        _cell("webgl", "glsl", f"{_PROJECTION}\n{_CRASH}"),
    ]
    # The original already includes a colour output and never needs a projection.
    data["pairs"][1]["features"][0].update(name="fragment", category="stage")
    assert not probes.matrix(data, "o/r").findings


def test_failed_checked_crossgl_companion_is_output_only():
    detail = f"{_EXCHANGE}\nCrossGL probe check failed: {_CRASH}"
    doc = coverage_report(*(_row("gles", d, detail) for d in ("input", "output")))
    (only,) = probes.rows(doc, "o/r").findings
    assert items_of(only.body) == {
        f"runtime/{_ES}/gles/output/function/memoryBarrierShared"
    }


def test_glsl_gradient_failure_reaches_tracker_from_the_real_output_path(monkeypatch):
    from tools.coverage import execution, gles_fragment_textures, runner, validators
    from tools.coverage.model import Feature

    name = "textureProjOffset"
    feature = Feature(
        "glsl",
        "function",
        name,
        gles_fragment_textures.SIGNATURES[name],
        group="texture-functions",
        crossgl=name,
        stage="fragment",
    )

    def validate(language, source, *args):
        rejected = "CROSSGL_LOCATION(0) in vec2 uv;" in source
        return validators.Verdict(not rejected, _REJECTION if rejected else "")

    monkeypatch.setattr(runner, "lower", lambda feature: ("", ""))
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(runner, "_validated", validate)
    result = runner.run_output(feature, "glsl")
    assert result.outcome == "supported" and not execution.executable(result)
    data = report.build([result], ["glsl"], ["output"], execute=True)
    (finding,) = probes.rows(report.loads(report.dumps(data)), "o/r").findings
    assert finding.key == f"probe/glsl/runtime/{_GL}"
    assert "the translated gradient failed validation" in finding.body
