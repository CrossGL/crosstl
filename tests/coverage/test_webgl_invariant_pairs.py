"""A matching transform-feedback buffer does not prove position invariance."""

import subprocess
from dataclasses import replace

import pytest

from tools.coverage import execution, validators, webgl, webgl_invariant, webgl_pairs
from tools.coverage.model import Feature, Result


def _row(target):
    version = "330 core" if target == "glsl" else "300 es"
    vertex = "in vec4 position;\nvoid main() { gl_Position = position * 2.0; }\n"
    return Result(
        Feature("webgl", "graphics", "invariant-position", None, stage="vertex"),
        "pair",
        "supported",
        sources=(
            "#version 300 es\ninvariant gl_Position;\n" + vertex,
            f"#version {version}\n" + vertex,
        ),
        into=target,
    )


@pytest.mark.parametrize("target", ("gles", "glsl"))
def test_the_exact_position_assignment_must_belong_to_the_translated_profile(
    monkeypatch, target
):
    row = _row(target)
    original, translated = row.sources
    assert execution.executable(row)
    for sources in (
        (original[1:], translated),
        (original, translated[1:]),
        (original, _row("glsl" if target == "gles" else "gles").sources[1]),
    ):
        assert not execution.executable(replace(row, sources=sources))
    es = target == "gles"
    field = "'gl_Position'" if es else "gl_Position: direct index for structure"
    kind = ("highp " if es else "") + "4-component vector of float"
    # glslang 16.6.0 spells Position differently for the desktop block member.
    assignment = (
        f"0:6      move second child to first child ( temp {kind})\n"
        f"0:6        {field} ( gl_Position {kind} Position)\n"
    )
    tree = (
        f"Shader version: {300 if es else 330}\n"
        "0:5  Function Definition: main( ( global void)\n"
        "0:6    Sequence\n"
        f"{assignment}"
        "0:?   Linker Objects\n"
        f"0:?     'position' (layout( location=0) in {kind})\n"
    )
    retained = tree.replace("( gl_Position", "( invariant gl_Position")
    monkeypatch.setattr(validators, "command", lambda _: ("glslangValidator",))

    def run(args, **kwargs):
        assert args == ["glslangValidator", "-i", "--stdin", "-S", "vert"]
        assert kwargs["input"] == translated
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(webgl_invariant, "position", lambda text: text == "ANGLE")
    values = list(webgl._positions(row.feature.name))
    sample = {"values": values, "module": "ANGLE"}

    def judge(first=sample, second=sample):
        return webgl._judge(
            row, "Mesa", [first, second], device=webgl_pairs.device(target)
        )

    # Even a spurious ANGLE module on the Mesa result cannot substitute for its tree.
    output = tree
    assert execution.failure(judge().detail) == execution.LOST_INVARIANCE
    output = retained
    result = judge()
    assert (
        result.runtime == webgl_pairs.device(target) and result.outcome == "supported"
    )
    # The validator and renderer could preprocess these programs differently.
    for directive in ("#ifdef GL_VENDOR", "#pragma STDGL invariant(all)"):
        shader = translated.replace("in vec4", directive + "\nin vec4")
        assert (
            webgl_invariant.translated_position(
                replace(row, sources=(original, shader))
            )
            is None
        )
    (disabled,), used = execution.run([result], "none")
    assert not disabled.runtime and not used
    assert not judge({"values": values}).runtime
    for short in ({"values": values[:-1]}, {"values": values[:-4]}):
        assert not judge(second=short).runtime
    for output in (
        "",
        retained.replace("Shader version:", "Unknown:"),
        retained.replace("main(", "helper("),
        retained.partition("Linker Objects")[0],
        retained.replace(" Position)", " PointSize)"),
        retained + tree,
        retained.replace("Shader version: ", "Shader version: 1"),
        tree.replace(assignment, assignment * 2),
        tree.replace(assignment, ""),
    ):
        checked = judge()
        assert not checked.runtime and "no verified invariant" in checked.unrun

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("glslangValidator", validators.TIMEOUT)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert not judge().runtime
    monkeypatch.setattr(validators, "command", lambda _: ())
    assert not judge().runtime
