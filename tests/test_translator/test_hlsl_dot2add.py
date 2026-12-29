"""HLSL dot2add multiplies native half operands before its float accumulation in DXC SPIR-V."""

import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

_KERNEL = """
RWStructuredBuffer<float> values : register(u0);
RWStructuredBuffer<float> results : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float16_t2 a = float16_t2(values[0], values[1]);
    float16_t2 b = float16_t2(values[2], values[3]);
    results[0] = dot2add(a, b, values[4]);
}
"""
_TARGETS = {
    "rust": "rust",
    "vulkan": "spirv",
    "opengl": "glsl",
    "gles": "gles",
    "wgsl": "wgsl",
}


def _translate(tmp_path, target, source=_KERNEL, native_half=False):
    path = tmp_path / "test.hlsl"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend=target,
        source_options={"enable_16bit_types": native_half},
        format_output=False,
    )


@pytest.mark.parametrize(
    "spelling, native_half, expected",
    [
        ("float16_t", False, "F16Vec2"),
        ("half", True, "F16Vec2"),
        ("half", False, "Vec2"),
        ("float", True, "Vec2"),
    ],
)
def test_rust_uses_the_resolved_operand_precision(
    tmp_path, spelling, native_half, expected
):
    source = _KERNEL.replace("float16_t", spelling)
    rust = _translate(tmp_path, "rust", source, native_half)
    assert f"cgl_a: {expected}, cgl_b: {expected}, cgl_c: f32" in rust


def test_half_and_float_calls_keep_separate_helpers_in_one_program(tmp_path):
    source = _KERNEL.replace(
        "results[0] =",
        "results[1] = dot2add(float2(a), float2(b), values[4]); results[0] =",
    )
    rust = _translate(tmp_path, "rust", source)
    assert rust.count("cgl_a: F16Vec2, cgl_b: F16Vec2, cgl_c: f32") == 1
    assert rust.count("cgl_a: Vec2, cgl_b: Vec2, cgl_c: f32") == 1


@pytest.mark.parametrize("target", ["directx", "slang", "cgl"])
def test_targets_with_dot2add_keep_the_intrinsic(tmp_path, target):
    code = _translate(tmp_path, target)
    assert "dot2add(a, b," in code
    assert "cgl_rule_hlsl_dot2add" not in code


def test_user_defined_dot2add_is_preserved(tmp_path):
    source = (
        "float dot2add(float16_t2 a, float16_t2 b, float c) { return c; }\n" + _KERNEL
    )
    code = _translate(tmp_path, "rust", source)
    assert "fn dot2add(" in code
    assert "cgl_rule_hlsl_dot2add" not in code


def test_slang_input_keeps_its_own_dot_product_convention(tmp_path):
    source = _KERNEL.replace("float16_t2", "half2").replace(
        "[numthreads", '[shader("compute")]\n[numthreads'
    )
    path = tmp_path / "test.slang"
    path.write_text(source)
    rust = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "cgl_a: Vec2, cgl_b: Vec2, cgl_c: f32" in rust


@pytest.mark.parametrize("target", _TARGETS)
def test_only_the_products_round_to_binary16(tmp_path, target):
    code = _translate(tmp_path, target)
    language = _TARGETS[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan"
        or lowering.can_lower("glsl" if target == "gles" else language)
    ):
        pytest.skip(f"requires the {target} compiler and spirv-as")
    env = _vulkan_runtime()
    if not env:
        pytest.skip("requires a Vulkan host with vkrun")
    assembly = execution.as_spirv(language, code)
    assert assembly, code
    # These half operands have inexact products. Rounding the sum instead
    # or promoting the factors before multiplying changes the result.
    accumulator = 0.8530862331390381
    inputs = struct.pack(
        "<5f", -3.671875, -3.8671875, 2.50390625, 3.30078125, accumulator
    )
    _, output = _run(tmp_path, env, assembly, [inputs, bytes(4)])
    assert output == struct.pack("<f", -9.1953125 - 12.765625 + accumulator)
