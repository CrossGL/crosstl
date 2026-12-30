"""An unchanged rendered value cannot prove a GLSL ES declaration survived."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_compute import _probe as _compute
from tests.coverage.test_gles_feedback import _row as _vertex
from tests.coverage.test_gles_fragments import _row as _fragment
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_feedback,
    gles_fragments,
    gles_qualifiers,
    validators,
)


@pytest.mark.parametrize(
    "name,row,qualifier,lost,value,mutation",
    [
        (
            "invariant-position",
            _vertex,
            "invariant gl_Position;",
            execution.LOST_INVARIANCE,
            "position * 2.0",
            "position * 1.0",
        ),
        (
            "conservative-depth",
            _fragment,
            "layout(depth_greater) out float gl_FragDepth;",
            execution.LOST_CONSERVATIVE_DEPTH,
            "uv.x * 0.5",
            "uv.y * 0.5",
        ),
    ],
)
def test_qualifier_and_output_are_independently_required(
    name, row, qualifier, lost, value, mutation
):
    if not validators.available("gles"):
        pytest.skip("requires the GLSL ES validator")
    cases = [_compute()]
    for direction in ("input", "output"):
        shader = row(name, direction)
        source, target = shader.sources
        hidden = f"#if 0\n{qualifier}\n#endif"
        assert all(qualifier in text and value in text for text in shader.sources)
        cases.extend(
            [
                shader,
                replace(shader, sources=(source, target.replace(qualifier, ""))),
                replace(shader, sources=(source, target.replace(qualifier, hidden))),
                replace(shader, sources=(source, target.replace(value, mutation))),
                replace(shader, sources=(source.replace(qualifier, hidden), target)),
                replace(shader, sources=(source.replace(value, mutation), target)),
            ]
        )
    cases.append(_compute())
    results = _run(cases)
    assert len(results) == len(cases)
    assert results[0].runtime == results[-1].runtime == gles_compute.RUNTIME
    if name == "conservative-depth" and all(
        "GL_EXT_conservative_depth" in r.unrun and "not supported" in r.unrun
        for r in results[1:-1]
    ):
        pytest.skip("requires GL_EXT_conservative_depth on the ES driver")
    for index in (1, 7):
        ok, dropped, inactive, bad, reference, values = results[index : index + 6]
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        for failed in (dropped, inactive):
            assert (
                failed.outcome == "wrong" and execution.failure(failed.detail) == lost
            ), failed
        assert (
            bad.outcome == "wrong"
            and execution.failure(bad.detail) == execution.DIVERGED
        ), bad
        assert (
            not reference.runtime
            and gles_qualifiers.NATIVE_MISSING[name] in reference.unrun
        ), reference
        host = gles_feedback if name == "invariant-position" else gles_fragments
        assert not values.runtime and host.NATIVE_MISMATCH in values.unrun, values


def test_depth_promise_uses_the_near_plane_and_rejects_a_different_promise():
    name = "conservative-depth"
    row = _fragment(name)
    native, target = row.sources
    assert "gl_Position.z = -1.0;" in gles_fragments._vertex(native, name)
    for before, after in (
        ("depth_greater", "depth_less"),
        ("depth_greater", "depth_unchanged"),
        ("uv.x * 0.5", "-2.0"),
    ):
        shader = target.replace(before, after)
        assert shader != target
        assert "unrun" in gles_fragments.compare((native, shader), name, object())


@pytest.mark.parametrize("native", [False, True])
def test_absent_or_partial_compiler_evidence_never_supplies_a_result(
    monkeypatch, native
):
    shader = _vertex("invariant-position")
    source = shader.sources[0 if native else 1]

    def compare():
        result = gles_qualifiers.check(source, shader.feature.name, native=native)
        assert set(result) == {"unrun"}
        return result["unrun"]

    monkeypatch.setattr(validators, "command", lambda _: ())
    assert "missing glslangValidator" in compare()
    monkeypatch.setattr(validators, "command", lambda _: ("glslangValidator",))

    class Partial:
        returncode = 0
        stdout = "Shader version: 320\nFunction Definition: main( ( global void)\n"

    monkeypatch.setattr(gles_qualifiers.subprocess, "run", lambda *a, **kw: Partial())
    assert "missing glslang intermediate tree" in compare()
