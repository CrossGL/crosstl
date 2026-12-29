"""The corpus checks both sides of graphics programs emitted for WebGL or desktop GLSL."""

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
    "extra,stages,expected",
    [
        ("", STAGES, ["vert", "frag", "link"]),
        (
            "#ifdef GL_COMPUTE_SHADER\nvoid main() {}\n#endif\n",
            (*STAGES, "compute"),
            ["vert", "frag", "comp", "link"],
        ),
        ("layout(buffer_reference) buffer B { uint n; };\n", STAGES, ["vert", "frag"]),
        (
            "#ifdef GL_GEOMETRY_SHADER\nvoid main() {}\n#endif\n",
            (*STAGES, "geometry"),
            ["vert", "frag", "geom"],
        ),
    ],
)
def test_desktop_link_keeps_separate_compute_and_vulkan_checks(
    tmp_path, monkeypatch, extra, stages, expected
):
    program = tmp_path / "graphics.glsl"
    program.write_text(PROGRAM.replace("300 es", "430 core") + extra)
    compiler = SimpleNamespace(available=True, command=("glslangValidator",))
    monkeypatch.setattr(checks, "tool", lambda name: compiler)
    calls = []

    def compile_shader(args, *, timeout):
        argv = tuple(map(str, args))
        assert timeout == checks.TIMEOUT
        if "-l" in argv:
            calls.append("link")
            assert [Path(name).suffix for name in argv[2:]] == [".vert", ".frag"]
            for name in argv[2:]:
                assert Path(name).read_text().count("void main") == 1
        else:
            assert ("--target-env" in argv) == ("buffer_reference" in extra)
            calls.append(argv[argv.index("-S") + 1])
        return CommandResult(argv, "accepted", 0, "")

    monkeypatch.setattr(checks, "run", compile_shader)
    assert checks.check(program, "glsl", stages)["verdict"] == "accepted"
    assert calls == expected


def test_standalone_vertex_artifacts_do_not_request_a_fragment_stage(tmp_path):
    if not checks.tool("glslangValidator").available:
        pytest.skip("glslangValidator is required to compile a separate stage")
    program = tmp_path / "vertex.glsl"
    program.write_text(
        PROGRAM.split("#if defined(GL_FRAGMENT_SHADER)")[0].replace(
            "300 es", "430 core"
        )
    )
    verdict = checks.check(program, "glsl", ("vertex",))
    assert verdict["verdict"] == "accepted", verdict["log"]
    assert len(verdict["commands"]) == 1 and "-S vert" in verdict["commands"][0]


@pytest.mark.parametrize("target", ["essl", "glsl"])
@pytest.mark.parametrize(
    ("source", "expected", "commands"),
    [
        (PROGRAM, "usable", 3),
        (PROGRAM.replace("uv = vec2(1.0)", "uv = absent"), "invalid", None),
        (PROGRAM.replace("vec4(uv.xy", "vec4(absent.xy"), "invalid", None),
        (PROGRAM.replace("void main() { color", "void helper() { color"), "invalid", 3),
        (
            PROGRAM.replace("void main() { gl_Position", "void helper() { gl_Position"),
            "invalid",
            3,
        ),
        (PROGRAM.split("#if defined(GL_FRAGMENT_SHADER)")[0], "invalid", 2),
        (PROGRAM.replace("in vec2 uv", "in vec3 uv"), "invalid", 3),
        (PROGRAM.replace("precision highp float;", "syntax error;"), "invalid", 1),
    ],
)
def test_glslang_checks_both_program_bodies_and_their_interface(
    tmp_path, target, source, expected, commands
):
    if not checks.tool("glslangValidator").available:
        pytest.skip("glslangValidator is required to link graphics programs")
    if target == "glsl":
        source = source.replace("300 es", "430 core")
    program = tmp_path / f"program.{target}.glsl"
    program.write_text(source)
    verdict = checks.check(program, target, STAGES)
    assert (
        run.classify({"status": "translated"}, verdict, program, target) == expected
    ), verdict["log"]
    if commands is not None:
        assert len(verdict["commands"]) == commands
    assert "crosstl-glslang-" not in verdict["log"]
    assert program.read_text() == source
