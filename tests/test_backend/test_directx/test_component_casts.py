"""HLSL casts to and from arrays and structures convert component by component."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import DirectXImportRefused
from tests.test_translator.test_slang_value_resizes import run_compute

DECLARATIONS = """
static const uint M = 2;
typedef float A3[3];
typedef float2 Pair;
struct S { float a; int b[M]; Pair c; };
struct U { S s[2]; uint u; bool f; };
RWStructuredBuffer<float> value : register(u0);
RWStructuredBuffer<float> result : register(u1);
RWStructuredBuffer<S> records : register(u2);
float sum(A3 v) { return v[0] + v[1] * 2 + v[2] * 4; }
float next() { return value[0]; }
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float x = value[tid.x];
    float4 v = float4(x, 2.5, 3, 4);
    float r = 0;
    %s
    result[tid.x] = r;
}
"""


def translate(tmp_path, body, backend="cgl"):
    source = tmp_path / "casts.hlsl"
    source.write_text(DECLARATIONS % body)
    return crosstl.translate(str(source), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "body, expected",
    [
        ("float a[3] = (float[3])x;", "float a[3] = float[3](x, x, x);"),
        ("A3 a = (A3)x;", "float[3](x, x, x);"),
        ("typedef int I2[2]; I2 a = (I2)x;", "int[2](int(x), int(x));"),
        ("int a[2] = (int[2])x;", "int a[2] = int[2](int(x), int(x));"),
        (
            "float2 a[2] = (float2[2])v;",
            "vec2 a[2] = vec2[2](vec2(v.x, v.y), vec2(v.z, v.w));",
        ),
        (
            "float a[2][2] = (float[2][2])x;",
            "float a[2][2] = float[2][2](float[2](x, x), float[2](x, x));",
        ),
        ("S s = (S)x;", "S(x, int[2](int(x), int(x)), vec2(x));"),
        ("float a[4] = {1, 2, 3, x}; v = (float4)a;", "vec4(a[0], a[1], a[2], a[3]);"),
        (
            "float a[4] = {1, 2, 3, x}; float2x2 m = (float2x2)a;",
            "mat2(a[0], a[2], a[1], a[3]);",
        ),
        ("S s = (S)0; v.xy = (float2)s;", "vec2(s.a, float(s.b[0]));"),
        (
            "float b[2][2] = {1, 2, 3, x}; float a[4] = (float[4])b;",
            "float[4](b[0][0], b[0][1], b[1][0], b[1][1]);",
        ),
        ("S s = (S)0; S t = (S)s;", "S t = s;"),
        (
            "float a[2] = (float[2])(sin(x) * 2);",
            "float[2](float(sin(x) * 2), float(sin(x) * 2));",
        ),
    ],
)
def test_casts_write_every_component(tmp_path, body, expected):
    assert expected in translate(tmp_path, body)


@pytest.mark.parametrize(
    "body, reason",
    [
        ("float a[3] = (float[3])next();", "evaluated once"),
        ("float a[3] = (float[3])(x++);", "evaluated once"),
        ("S s = (S)v;", "fewer components"),
    ],
)
def test_casts_that_cannot_be_written_are_refused(tmp_path, body, reason):
    with pytest.raises(DirectXImportRefused, match=reason):
        translate(tmp_path, body)


BODY = """
    float a[3] = (float[3])x; r += sum(a);
    r += 10 * sum((A3)int(x));
    S z = (S)0; r += z.a + z.b[1] + z.c.y;
    U u = (U)x; r += u.s[1].c.y + u.s[0].b[1] * 7 + u.u * 100 + (u.f ? 1000 : 0);
    float2x2 m = (float2x2)v; float l[4] = (float[4])m; r += l[1] * 3 + l[2] * 11;
    float3 w = (float3)a; r += w.z;
    records[tid.x] = (S)x; r += records[tid.x].b[1] * 13;
    if (tid.x == 0) records[3] = (S)0;
"""


@pytest.mark.parametrize("backend", ["opengl", "directx", "vulkan"])
def test_casts_give_the_same_values(tmp_path, backend):
    commands = {
        "opengl": ("glslangValidator", "a.comp", ["--target-env", "vulkan1.3"]),
        "vulkan": ("spirv-as", "a.spvasm", ["--target-env", "vulkan1.1"]),
        "directx": (
            "dxc",
            "a.hlsl",
            [
                "-T",
                "cs_6_0",
                "-E",
                "CSMain",
                "-spirv",
                "-fspv-target-env=vulkan1.3",
                "-fvk-use-dx-layout",
            ],
        ),
    }
    tool, name, options = commands[backend]
    code = translate(tmp_path, BODY, backend)
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    (tmp_path / name).write_text(code)
    binary = tmp_path / "a.spv"
    output = "-Fo" if backend == "directx" else "-o"
    compiled = subprocess.run(
        [tool, *options, str(tmp_path / name), output, str(binary)],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    values = [1.0, 2.0, 3.5]

    def expected(x):
        whole = int(x)
        total = x * 7 + 10 * whole * 7
        total += x + whole * 7 + whole * 100 + 1000
        return total + 2.5 * 3 + 3 * 11 + x + whole * 13

    buffers = run_compute(
        tmp_path, binary, [("f", values), ("f", [0.0] * 3), ("f", [9.0] * 20)]
    )
    assert buffers[1] == pytest.approx([expected(x) for x in values])
    # Each record starts with x; the last one is zero.
    assert buffers[2][0:15:5] == pytest.approx(values)
    assert buffers[2][15:] == [0.0] * 5
