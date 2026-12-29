"""WebGL corpus checks must compile both stages even when GLSL ES has no stage macros."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from .corpus import checks, run
from .process import CommandResult

PROGRAM = """#version 300 es
precision highp float;
#ifdef GL_VERTEX_SHADER
out vec2 uv;
void main() { gl_Position = vec4(0.0); uv = vec2(1.0); }
#endif
#if defined(GL_FRAGMENT_SHADER)
in vec2 uv;
out vec4 color;
void main() { color = vec4(uv.xy, 0.0, 1.0); }
#endif
"""
STAGES = ("fragment", "vertex")


def test_linker_uses_checked_webgl_source_and_preserves_timeout(tmp_path, monkeypatch):
    program = tmp_path / "program.essl.glsl"
    text = PROGRAM.replace(
        "precision highp float;",
        "#extension GL_ANGLE_clip_cull_distance : require\nprecision highp float;",
    )
    program.write_text(text)
    command = ("pinned", "glslangValidator")
    compiler = SimpleNamespace(available=True, command=command)
    monkeypatch.setattr(checks, "tool", lambda name: compiler)
    calls = []

    def compile_shader(args, *, timeout):
        argv = tuple(map(str, args))
        assert argv[:2] == command and timeout == checks.TIMEOUT
        calls.append(argv[2:])
        if "-l" in argv:
            vertex, fragment = (Path(name) for name in argv[-2:])
            assert (vertex.suffix, fragment.suffix) == (".vert", ".frag")
            for stage in (vertex, fragment):
                source = stage.read_text()
                assert source.startswith("#version 450")
                assert source.count("void main") == 1
                assert ("gl_Position =" in source) == (stage == vertex)
                assert ("color =" in source) == (stage == fragment)
            return CommandResult(
                argv, "timeout", None, f"{fragment}:18: link timed out"
            )
        assert Path(argv[-1]).read_text() == checks.webgl_checked_source(text)
        return CommandResult(argv, "accepted", 0, "")

    monkeypatch.setattr(checks, "run", compile_shader)
    verdict = checks.check(program, "essl", (*STAGES, "compute"))
    assert [call[:2] for call in calls[:2]] == [("-S", "vert"), ("-S", "frag")]
    assert len(calls) == 3 and calls[2][0] == "-l"
    assert verdict["log"] == "probe.frag:18: link timed out"
    assert (
        run.classify({"status": "translated"}, verdict, program, "essl")
        == "validator-timeout"
    )
    assert program.read_text() == text


def test_missing_tool_does_not_link_or_report_invalid(tmp_path, monkeypatch):
    program = tmp_path / "program.essl.glsl"
    program.write_text(PROGRAM)
    monkeypatch.setattr(
        checks, "tool", lambda name: SimpleNamespace(available=False, reason="missing")
    )
    verdict = checks.check_essl(program, STAGES)
    assert verdict == {"verdict": "unavailable", "commands": [], "log": "missing"}


@pytest.mark.parametrize(
    ("source", "expected", "commands"),
    [
        (PROGRAM, "usable", 3),
        (PROGRAM.replace("uv = vec2(1.0)", "uv = absent"), "invalid", None),
        (PROGRAM.replace("vec4(uv.xy", "vec4(absent.xy"), "invalid", None),
        (PROGRAM.replace("void main() { color", "void helper() { color"), "invalid", 3),
        (PROGRAM.split("#if defined(GL_FRAGMENT_SHADER)")[0], "invalid", 2),
        (PROGRAM.replace("in vec2 uv", "in vec3 uv"), "invalid", 3),
        (PROGRAM.replace("precision highp float;", "syntax error;"), "invalid", 1),
    ],
)
def test_glslang_checks_both_program_bodies_and_their_interface(
    tmp_path, source, expected, commands
):
    if not checks.tool("glslangValidator").available:
        pytest.skip("glslangValidator is required to compile a WebGL program")
    program = tmp_path / "program.essl.glsl"
    program.write_text(source)
    verdict = checks.check(program, "essl", STAGES)
    assert (
        run.classify({"status": "translated"}, verdict, program, "essl") == expected
    ), verdict["log"]
    if commands is not None:
        assert len(verdict["commands"]) == commands
    assert "crosstl-glslang-" not in verdict["log"]
    assert program.read_text() == source
