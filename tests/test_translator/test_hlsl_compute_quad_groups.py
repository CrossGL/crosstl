"""An HLSL compute entry point carries the quads its thread group size forms (#4840).

HLSL reads 2x2 quads when the x and y thread counts are even and four consecutive ``SV_GroupIndex`` values
otherwise. CrossGL quads are four consecutive lanes unless the stage declares a group, so without the layout every
target read the wrong threads for an 8x8 group.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused

QUADS = "layout(derivative_group_quadsKHR) in;"
LINEAR = "layout(derivative_group_linearKHR) in;"
HEADER = """RWStructuredBuffer<float> values : register(u0);
Texture2D<float4> image : register(t0);
SamplerState state : register(s0);
"""


def _translate(tmp_path, body, size="8, 8, 1", backend="cgl", helpers=""):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        f"{HEADER}{helpers}\n[numthreads({size})]\n"
        f"void main(uint index : SV_GroupIndex) {{ {body} }}\n"
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _assert_glslang_accepts(tmp_path, glsl):
    if shutil.which("glslangValidator"):
        (tmp_path / "out.comp").write_text(glsl)
        result = subprocess.run(
            ["glslangValidator", "-S", "comp", "out.comp"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "size, layout",
    [
        ("8, 8, 1", QUADS),
        ("2, 6, 3", QUADS),
        ("12, 1, 1", LINEAR),
        ("4, 3, 1", LINEAR),
        ("3, 1, 1", None),
        ("2, 1, 1", None),
    ],
)
def test_the_thread_group_size_picks_the_quads(tmp_path, size, layout):
    crossgl = _translate(tmp_path, "values[index] = QuadReadAcrossY(index);", size)

    assert [line for line in (QUADS, LINEAR) if line in crossgl] == (
        [layout] if layout else []
    )


@pytest.mark.parametrize(
    "value",
    [
        "QuadReadLaneAt(float(index), 3)",
        "QuadAny(index == 5) ? 1.0 : 0.0",
        "ddy_fine(float(index))",
        "image.Sample(state, float2(index, 0)).x",
        "image.CalculateLevelOfDetail(state, float2(index, 0))",
    ],
)
def test_operations_that_read_quads_declare_them(tmp_path, value):
    assert QUADS in _translate(tmp_path, f"values[index] = {value};")


@pytest.mark.parametrize(
    "value, helpers",
    [
        ("WaveReadLaneFirst(float(index))", ""),
        ("image.SampleLevel(state, float2(index, 0), 0).x", ""),
        ("fwidth(float(index))", "float fwidth(float x) { return x; }"),
        ("float(index)", "float unused(float x) { return QuadReadAcrossX(x); }"),
    ],
)
def test_a_stage_that_reads_no_quads_declares_none(tmp_path, value, helpers):
    crossgl = _translate(tmp_path, f"values[index] = {value};", helpers=helpers)

    assert "derivative_group" not in crossgl


def test_quads_read_through_functions_and_methods_are_declared(tmp_path):
    helpers = """struct Pair { float a; float across() { return QuadReadAcrossX(a); } };
float helper(float x) { Pair pair; pair.a = x; return pair.across(); }"""

    crossgl = _translate(tmp_path, "values[index] = helper(index);", helpers=helpers)

    assert QUADS in crossgl


def test_a_constant_thread_count_is_written_as_its_value(tmp_path):
    crossgl = _translate(
        tmp_path,
        "values[index] = QuadReadAcrossY(index);",
        "WIDTH, WIDTH * 2, 1",
        helpers="static const uint WIDTH = 4;",
    )

    assert QUADS in crossgl
    assert "numthreads(4, 8, 1)" in crossgl


def test_a_specialized_thread_count_is_not_folded(tmp_path):
    crossgl = _translate(
        tmp_path,
        "values[index] = QuadReadAcrossY(index);",
        "WIDTH, 8, 1",
        helpers="[[vk::constant_id(3)]] const uint WIDTH = 8;",
    )

    assert "derivative_group" not in crossgl
    assert "numthreads(WIDTH, 8, 1)" in crossgl


def test_glsl_takes_derivatives_in_a_stage_that_declares_its_quads(tmp_path):
    helpers = "float slope(float x) { return ddx(x) + fwidth(x); }"
    body = "values[index] = slope(index) + ddy(float(index)) + image.Sample(state, float2(index, 0)).x;"

    glsl = _translate(tmp_path, body, backend="opengl", helpers=helpers)

    assert QUADS in glsl
    assert "dFdy(" in glsl
    _assert_glslang_accepts(tmp_path, glsl)


def test_glsl_refuses_derivatives_without_quads(tmp_path):
    with pytest.raises(Exception, match="declare a derivative group"):
        _translate(
            tmp_path, "values[index] = ddx(float(index));", "3, 1, 1", backend="opengl"
        )


def test_glsl_es_writes_linear_quads_only_without_derivatives(tmp_path):
    glsl = _translate(
        tmp_path, "values[index] = QuadReadAcrossX(index);", "4, 1, 1", backend="gles"
    )
    assert "derivative_group" not in glsl

    for body, size in (
        ("values[index] = ddx(float(index));", "4, 1, 1"),
        ("values[index] = QuadReadAcrossX(index);", "8, 8, 1"),
    ):
        with pytest.raises(OpenGLLoweringRefused, match="does not exist in GLSL ES"):
            _translate(tmp_path, body, size, backend="gles")
