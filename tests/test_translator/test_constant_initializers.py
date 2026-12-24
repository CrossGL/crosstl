"""Initializers and constants written with implicit conversions, missing elements or named sizes."""

import shutil
import subprocess

import pytest

import crosstl

PROGRAM = """shader Probe {{
    const int COUNT = 3;
    const int A = 1;
    {constants}
    buffer float values[];
    compute {{
        layout(local_size_x = 1) in;
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            float x = values[i];
            {body}
        }}
    }}
}}
"""


def _translate(tmp_path, target, body, constants=""):
    source = tmp_path / "probe.cgl"
    source.write_text(PROGRAM.format(body=body, constants=constants), encoding="utf-8")
    output = crosstl.translate(str(source), backend=target)
    tool, suffix, arguments = {
        "wgsl": ("naga", "wgsl", []),
        "slang": (
            "slangc",
            "slang",
            ["-target", "spirv", "-o", str(tmp_path / "o.spv")],
        ),
    }[target]
    if shutil.which(tool):
        path = tmp_path / f"probe.{suffix}"
        path.write_text(output, encoding="utf-8")
        result = subprocess.run(
            [tool, str(path), *arguments], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return output


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            "float a[2] = float[2](A, 2.0); values[i] = a[0];",
            "array<f32, 2>(f32(A), 2.0)",
        ),
        ("int a[2] = {1, 2u}; values[i] = float(a[1]);", "array<i32, 2>(1, i32(2u))"),
        (
            "float a[2][1] = {{x}, {2.0}}; values[i] = a[1][0];",
            "array<array<f32, 1>, 2>(array(x), array(2.0))",
        ),
        (
            "float a[2][2] = {{x}, {2.0, 3.0}}; values[i] = a[0][1];",
            "array<array<f32, 2>, 2>(array<f32, 2>(x, f32()), array(2.0, 3.0))",
        ),
        (
            "float a[COUNT] = {x, 1.0}; values[i] = a[2];",
            "array<f32, 3>(x, 1.0, f32())",
        ),
        ("float a[COUNT - 1] = {x}; values[i] = a[1];", "array<f32, 2>(x, f32())"),
        (
            "float a[COUNT] = float[COUNT](x); values[i] = a[2];",
            "array<f32, COUNT>(x, f32(), f32())",
        ),
        ("uint u = 1 - 2; values[i] = float(u);", "u32(i32((1 - 2)))"),
        ("uint u = uint(-(3 * 2)); values[i] = float(u);", "u32(i32(-(3 * 2)))"),
        ("half3 v = {x, 1.0, 2.0}; values[i] = float(v.z);", "2.0)"),
        ("half3 v = {x}; values[i] = float(v.y);", "f32(), f32())"),
        (
            "half2 a[2] = {{x, 1.0}, {2.0, 3.0}}; values[i] = float(a[1].y);",
            "vec2<f32>(2.0, 3.0)",
        ),
    ],
)
def test_wgsl_initializer(tmp_path, body, expected):
    assert expected in _translate(tmp_path, "wgsl", body)


def test_wgsl_constants_take_their_declared_type(tmp_path):
    output = _translate(
        tmp_path,
        "wgsl",
        "values[i] = float(B + C) + F;",
        "const uint B = A; const uint C = -1; const float F = A;",
    )
    for declaration in (
        "const B: u32 = u32(A);",
        "const C: u32 = u32(-1i);",
        "const F: f32 = f32(A);",
    ):
        assert declaration in output


def test_wgsl_refuses_too_many_values_for_a_named_size(tmp_path):
    with pytest.raises(Exception, match="expects at most 3 elements, got 4"):
        _translate(
            tmp_path,
            "wgsl",
            "float a[COUNT] = float[COUNT](x, 1.0, 2.0, 3.0); values[i] = a[0];",
        )


LOCAL_SIZES = """const int N = 2;
            const uint M = N * 2;
            const int unused = 5;
            float a[M] = {x};
            { const int N = 3; float b[N] = {x}; a[1] = b[2]; }
            values[i] = a[3] + float(unused);"""


def test_local_constants_size_arrays(tmp_path):
    wgsl = _translate(tmp_path, "wgsl", LOCAL_SIZES)
    assert "const N: i32 = 2;" in wgsl
    assert "array<f32, 4>(x, f32(), f32(), f32())" in wgsl
    assert "array<f32, 3>(x, f32(), f32())" in wgsl
    slang = _translate(tmp_path, "slang", LOCAL_SIZES)
    assert "static const int N = 2;" in slang
    assert "static const uint M = N * 2;" in slang
    assert "static const int unused" not in slang


def test_run_time_local_is_not_a_static_constant(tmp_path):
    body = "const int n = int(i); float a[COUNT]; a[0] = x; values[i] = a[n];"
    assert "static const int n" not in _translate(tmp_path, "slang", body)


BIAS = """shader P {
    sampler2D t; sampler s;
    uniform Params { int k; };
    fragment {
        vec4 main(vec2 uv @ TEXCOORD0) @ gl_FragColor {
            return textureOffset(t, s, uv, ivec2(1, 1), k) + textureLod(t, s, uv, k)
                + textureLodOffset(t, s, uv, k, ivec2(1, 1)) + textureOffset(t, uv, ivec2(1, 1), k);
        }
    }
}
"""


def test_integer_bias_and_level_are_converted(tmp_path):
    source = tmp_path / "bias.cgl"
    source.write_text(BIAS, encoding="utf-8")
    wgsl = crosstl.translate(str(source), backend="wgsl")
    assert "textureSampleBias(t, s, uv, f32(_Params.k), vec2<i32>(1, 1))" in wgsl
    assert "textureSampleLevel(t, s, uv, f32(_Params.k))" in wgsl
    assert "textureSampleLevel(t, s, uv, f32(_Params.k), vec2<i32>(1, 1))" in wgsl
    assert "OpConvertSToF" in crosstl.translate(str(source), backend="vulkan")


def test_offset_bias_on_a_1d_texture_is_refused(tmp_path):
    source = tmp_path / "bias.cgl"
    source.write_text(
        BIAS.replace("sampler2D t", "sampler1D t")
        .replace("vec2 uv", "float uv")
        .replace("ivec2(1, 1)", "1"),
        encoding="utf-8",
    )
    with pytest.raises(Exception) as error:
        crosstl.translate(str(source), backend="wgsl")
    assert type(error.value).__name__ == "WGSLTextureBiasUnsupportedError"
