"""Metal programs that keep Apple's rasterization rate maps behind a function constant.

HLSL and GLSL output is the program with that constant off, and compiling it with the constant on is an error.
SPIR-V output is that program too, with the constant as an ordinary false value that carries no SpecId.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.metal_runtime_types import (
    MetalRuntimeTypeUnsupportedError,
)

SOURCE = """
#include <metal_stdlib>
using namespace metal;
constant bool useRates [[function_constant(5)]];
constant bool tinted [[function_constant(6)]];
struct VOut { float4 position [[position]]; };

float2 screen(float2 at, constant rasterization_rate_map_data* rates) {
    if (useRates) {
        rasterization_rate_map_decoder decoder(*rates);
        at = decoder.map_physical_to_screen_coordinates(at);
    }
    return at * 2.0;
}
float2 passed_on(constant rasterization_rate_map_data* rates, float2 at) { return screen(at, rates); }

fragment float4 sky(VOut in [[stage_in]],
                    constant rasterization_rate_map_data* rates [[buffer(7), function_constant(useRates)]],
                    constant float4& tint [[buffer(1)]]) {
    float2 at = passed_on(useRates ? rates : nullptr, in.position.xy);
    if (!useRates) at += 1.0;
    return tinted ? float4(at, 0, 1) * tint : float4(at, 0, 1);
}
"""


def _translate(tmp_path, target, source=SOURCE):
    path = tmp_path / "sky.metal"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_the_program_with_the_constant_off_is_written(tmp_path, target):
    code = _translate(tmp_path, target)
    assert "rasterization" not in re.sub(r"//.*|\"[^\"\n]*\"", "", code)
    assert not re.search(r"\brates\b|nullptr", code)
    assert not re.search(r"if\s*\(\s*!?\s*useRates", code)
    assert re.search(r"at \+= ", code)
    # The other constant still chooses at compile time.
    assert re.search(r"tinted\s*\)?\s*\?", code)


def _compile(tmp_path, target, code, rates):
    defines = {"CROSSGL_SPECIALIZE_useRates": rates, "CROSSGL_SPECIALIZE_tinted": "1"}
    defines = {name: value for name, value in defines.items() if value is not None}
    if target == "directx":
        path = tmp_path / "sky.hlsl"
        command = ["dxc", "-T", "ps_6_0", "-E", "PSMain", "-Fo", str(tmp_path / "o")]
        command += [f"-D{name}={value}" for name, value in defines.items()]
    else:
        path = tmp_path / "sky.frag"
        command = ["glslangValidator"]
        version, rest = re.match(r"(?s)(.*?#version[^\n]*\n)(.*)", code).groups()
        lines = [f"#define {name} {value}\n" for name, value in defines.items()]
        code = version + "".join(lines) + rest
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    path.write_text(code)
    return subprocess.run([*command, str(path)], capture_output=True, text=True)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_the_host_has_to_switch_the_constant_off(tmp_path, target):
    code = _translate(tmp_path, target)
    for value in ("0", "false"):
        result = _compile(tmp_path, target, code, value)
        assert result.returncode == 0, result.stdout + result.stderr
    for value in ("1", "true", None):
        assert _compile(tmp_path, target, code, value).returncode != 0


def test_spirv_writes_the_constant_off_without_a_spec_id(tmp_path):
    code = _translate(tmp_path, "vulkan")
    assert "rasterization" not in code
    # useRates (id 5) is a plain false constant now, so no pipeline can specialize it on.
    assert "SpecId 5" not in code
    assert "OpConstantFalse" in code
    # The other function constant still specializes.
    assert "SpecId 6" in code


@pytest.mark.parametrize("target", ["wgsl", "slang"])
def test_targets_without_a_switched_off_form_refuse_it(tmp_path, target):
    with pytest.raises(MetalRuntimeTypeUnsupportedError):
        _translate(tmp_path, target)


UNGUARDED = """
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 position [[position]]; };
fragment float4 plain(VOut in [[stage_in]],
                      constant rasterization_rate_map_data* rates [[buffer(7)]]) {
    rasterization_rate_map_decoder decoder(*rates);
    float2 at = decoder.map_screen_to_physical_coordinates(in.position.xy);
    float2 back = rasterization_rate_map_decoder(*rates).map_physical_to_screen_coordinates(at);
    return float4(back, 0, 1);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_an_entry_decoder_without_a_guard_is_the_identity(tmp_path, target):
    # With no rate map bound, screen and physical coordinates are the same coordinates.
    code = _translate(tmp_path, target, UNGUARDED)
    assert "rasterization" not in code
    assert not re.search(r"\brates\b", code)


@pytest.mark.parametrize(
    "old, new",
    [
        # A use that the constant does not guard.
        ("if (!useRates) at += 1.0;", "at += screen(at, rates);"),
        ("if (useRates) {", "if (at.x > 0) {"),
        # The parameter exists in every pipeline.
        (", function_constant(useRates)", ""),
        # The constant has a value.
        (
            "constant bool useRates [[function_constant(5)]]",
            "constant bool useRates = true",
        ),
    ],
)
def test_other_uses_stay_refused(tmp_path, old, new):
    assert old in SOURCE
    source = SOURCE.replace(old, new)
    if "screen(at, rates)" in new:
        source = source.replace(
            "float2 at = passed_on(useRates ? rates : nullptr,",
            "float2 at = passed_on(rates,",
        )
        source = source.replace("if (useRates) {", "{")
    with pytest.raises(MetalRuntimeTypeUnsupportedError):
        _translate(tmp_path, "directx", source)


def test_metal_output_keeps_the_map(tmp_path):
    code = _translate(tmp_path, "metal")
    assert "rasterization_rate_map_decoder" in code
    assert "has_to_be_false" not in code
