"""A module-scope variable whose initial value calls a function is set at the start of each entry point."""

import re
import shutil
import subprocess

import pytest

import crosstl

COMPUTE = """
RWStructuredBuffer<float> values : register(u0);
float start(int x) { return float(x) * 2.0; }
static float first = start(1);
static float second = first * 3.0;
static float third = sqrt(4.0);
float total(float x) { return x + first + second + third; }
[numthreads(1, 1, 1)]
void CSMain(uint3 first : SV_DispatchThreadID) { values[first.x] = total(values[first.x]); }
"""
GRAPHICS = """
float start(int x) { return float(x) * 2.0; }
static float scale = start(1);
struct Varyings { float4 position : SV_Position; };
Varyings VSMain(float4 position : POSITION) { Varyings o; o.position = position * scale; return o; }
float4 PSMain(Varyings i) : SV_Target { return i.position * scale; }
"""
SUFFIXES = {"directx": ".hlsl", "opengl": ".comp", "wgsl": ".wgsl", "vulkan": ".spvasm"}


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(tmp_path, target, code):
    path = tmp_path / f"out{SUFFIXES[target]}"
    path.write_text(code)
    binary = str(tmp_path / "out.spv")
    commands = {
        "directx": [["dxc", "-T", "cs_6_0", "-E", "CSMain", str(path)]],
        "opengl": [["glslangValidator", str(path)]],
        "wgsl": [["naga", str(path)]],
        "vulkan": [["spirv-as", str(path), "-o", binary], ["spirv-val", binary]],
    }[target]
    for command in commands:
        if shutil.which(command[0]) is None:
            return
        ran = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stdout + ran.stderr + code


@pytest.mark.parametrize("target", list(SUFFIXES))
def test_the_output_compiles(tmp_path, target):
    _check(tmp_path, target, _translate(tmp_path, COMPUTE, target))


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl"])
def test_the_values_are_set_in_order_before_the_entry_runs(tmp_path, target):
    code = _translate(tmp_path, COMPUTE, target)
    body = code.split("set_global_values() {", 1)[1].split("}", 1)[0]
    assert re.findall(r"^\s*(\w+) = ", body, re.M) == ["first", "second"]
    entry = code[re.search(r"(?:CSMain|main)\(.*\) \{", code).end() :]
    assert entry.split(";", 1)[0].strip() == "set_global_values()"


@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_each_entry_point_sets_them(tmp_path, target):
    code = _translate(tmp_path, GRAPHICS, target)
    assert len(re.findall(r"^\s*set_global_values\(\);", code, re.M)) == 2


@pytest.mark.parametrize("target", ["metal", "slang", "cuda"])
def test_targets_that_run_such_an_initializer_keep_it(tmp_path, target):
    code = _translate(tmp_path, COMPUTE, target)
    assert "set_global_values" not in code
    assert re.search(r"float first\w* = start\(1\);", code), code


def test_a_constant_initializer_stays(tmp_path):
    source = COMPUTE.replace("start(1)", "2.0")
    code = _translate(tmp_path, source, "directx")
    assert "set_global_values" not in code


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl"])
def test_a_library_without_an_entry_point_keeps_the_initializer(tmp_path, target):
    # No function of the output would set the value.
    code = _translate(tmp_path, COMPUTE.split("[numthreads", 1)[0], target)
    assert "set_global_values" not in code
    assert re.search(r"\bfirst(?:: f32)? = start\(1\);", code), code
