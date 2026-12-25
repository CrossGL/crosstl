"""SPIR-V calls of overloads that differ in the size or the element type of an array parameter."""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
RWStructuredBuffer<float> values : register(u0);

float total(float a[3]) { return a[0] + a[1] + a[2]; }
float total(float a[2]) { return a[0] * a[1]; }
float total(float3 a[2]) { return a[0].x + a[1].y; }
void fill(out float a[3]) { for (int k = 0; k < 3; k++) a[k] = 7; }
void fill(out float a[3], float v) { for (int k = 0; k < 3; k++) a[k] = v; }
void fill(out float3 a[3], float v) { for (int k = 0; k < 3; k++) a[k] = v; }

[numthreads(1, 1, 1)]
void main()
{
    float three[3] = {1, 2, 3};
    float two[2] = {4, 5};
    float3 vectors[2] = {float3(1, 2, 3), float3(4, 5, 6)};
    values[0] = total(three);
    values[1] = total(two);
    values[2] = total(vectors);
    float written[3];
    float3 wide[3];
    fill(written);
    values[3] = written[1];
    fill(written, 2);
    values[4] = written[1];
    fill(wide, 3);
    values[5] = wide[1].y;
}
"""


@pytest.fixture
def spirv(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend="vulkan", format_output=False)


def test_each_call_reaches_its_own_overload(spirv):
    called = re.findall(r"OpFunctionCall %\d+ (%\d+)", spirv)
    assert len(called) == 3
    assert len(set(called)) == 3


def test_the_module_is_valid(tmp_path, spirv):
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("SPIRV-Tools is not installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(spirv)
    for command in (["spirv-as", text, "-o", binary], ["spirv-val", binary]):
        result = subprocess.run(
            [str(part) for part in command], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
