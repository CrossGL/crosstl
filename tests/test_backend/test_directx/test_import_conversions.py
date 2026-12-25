"""``using`` directives in functions, one-row matrices and converted ``out`` arguments of HLSL input."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
RWStructuredBuffer<float> values : register(u0);

namespace A { float pick(float a) { return a; } }
namespace B { float pick(float a) { return a * 2; } }
float first(float a) { using namespace A; return pick(a); }
float second(float a) { using B::pick; return pick(a); }

void bump(inout int a, out uint b) { a += 1; b = a; }
int count(inout float a, int k) { a *= 2; return k + 1; }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = values[id.x];
    int n = (int)x;
    float1x3 row = {1, x, 3};
    float3x1 column = {x, 2, 3};
    float4 v = x;
    float r = 0;
    BODY
    values[id.x] = r;
}
"""

CASES = {
    "r = first(x) + second(x);": ["return A_pick(a);", "return B_pick(a);"],
    "r = row[0][2] + column[2][0] + row._m01 + column._31;": [
        "((row[2] + column[2]) + row.y) + column.z"
    ],
    "row[0][1] = 4; float3 whole = row[0]; r = whole.y;": [
        "row[1] = 4;",
        "vec3 whole = row;",
    ],
    "float3x3 m = mul(column, row); r = m[2][1] + mul(row, column);": [
        "mat3 m = outerProduct(column, row);",
        "dot(row, column)",
    ],
    "r = mul(row, float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1))[0][1] + transpose(row)[1][0];": [
        ")[1] + row[1]"
    ],
    "float w; bump(x, w); r = x + w;": [
        "bump_converted(x, w);",
        "void bump_converted(inout float p0, out float p1) {",
        "int v0 = int(p0);",
        "p1 = float(v1);",
    ],
    "r = count(n, 3) + n; bump(v.y, v.z); r += v.y;": [
        "count_converted(n, 3)",
        "bump_converted(v.y, v.z);",
    ],
}


def _translate(tmp_path, body, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE.replace("BODY", body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("body", CASES)
def test_import(tmp_path, body):
    text = _translate(tmp_path, body, "cgl")
    for expected in CASES[body]:
        assert expected in text


def test_an_argument_of_the_same_type_calls_the_function(tmp_path):
    text = _translate(tmp_path, "uint u; bump(n, u); r = n + u;", "cgl")
    assert "bump(n, u);" in text
    assert "_converted" not in text


@pytest.mark.parametrize("body", CASES)
@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_output_compiles(tmp_path, body, backend):
    text = _translate(tmp_path, body, backend)
    tool, suffix, options = {
        "directx": ("dxc", "hlsl", ["-T", "cs_6_6", "-E", "CSMain"]),
        "opengl": ("glslangValidator", "comp", ["-S", "comp"]),
        "vulkan": ("spirv-as", "spvasm", ["-o", str(tmp_path / "out.spv")]),
    }[backend]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / f"out.{suffix}"
    output.write_text(text)
    result = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + text
