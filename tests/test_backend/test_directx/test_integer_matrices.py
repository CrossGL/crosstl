"""Integer and boolean HLSL matrices keep their element order in HLSL and GLSL output."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
struct Pair { int2x3 m; int k; };
RWStructuredBuffer<float> values : register(u0);

Pair pair(int i)
{
    Pair p;
    p.m = int2x3(1, 2, 3, i, 5, 6);
    p.k = 2;
    return p;
}

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = values[id.x];
    int i = (int)x;
    BODY
    values[id.x] = r;
}
"""

CASES = {
    "int2x2 m = {1, i, 3, 4}; float r = m[0][1];": "transpose(int2x2(1, 3, i, 4))",
    "int2x3 m = {1, 2, 3, i, 5, 6}; float r = mul(m, int3(1, 2, 3)).y;": (
        "transpose(int3x2(1, i, 2, 5, 3, 6))"
    ),
    "float r = pair(i).m[1][0];": "transpose(int3x2(1, i, 2, 5, 3, 6))",
    "bool2x2 b = {x > 1, true, false, x > 2}; float r = b[0][1];": (
        "transpose(bool2x2((x > 1), false, true, (x > 2)))"
    ),
    "int2x2 m = {1, i, 3, 4}; float2x2 f = m; float r = f[0][1];": "float2x2(m)",
    "float2x2 f = {1, x, 3, 4}; int2x2 m = (int2x2)f; float r = m[0][1];": "int2x2(f)",
}


def _translate(tmp_path, body, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE.replace("BODY", body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("body", CASES)
def test_constructors_fill_columns(tmp_path, body):
    assert CASES[body] in _translate(tmp_path, body, "directx")


@pytest.mark.parametrize("body", CASES)
@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_output_compiles(tmp_path, body, backend):
    text = _translate(tmp_path, body, backend)
    output = tmp_path / ("out.hlsl" if backend == "directx" else "out.comp")
    output.write_text(text)
    if backend == "directx":
        tool = shutil.which("dxc")
        command = ["-T", "cs_6_6", "-E", "CSMain", str(output)]
    else:
        tool = shutil.which("glslangValidator")
        command = ["-S", "comp", str(output)]
    if tool is None:
        pytest.skip("the target compiler is not installed")
    result = subprocess.run([tool, *command], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr + text
