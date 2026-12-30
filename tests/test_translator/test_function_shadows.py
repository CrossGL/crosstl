"""A variable named like a function that is called where the variable is visible."""

import pytest

import crosstl
from tools.coverage import validators

KERNELS = """#include <metal_stdlib>
using namespace metal;
kernel void clampk(device float* o [[buffer(0)]], constant float& min [[buffer(1)]], constant float& max [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = o[i] < min ? min : (o[i] > max ? max : o[i]); }
kernel void other(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float max = o[i]; o[i] = metal::max(max, 1.0f) + metal::min(o[i], 2.0f); }
kernel void third(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float s = 0; for (int abs = 0; abs < 3; abs++) { s += metal::abs(o[i + abs]); } o[i] = s; }
"""
LENGTH = """#version 450
layout(location = 0) in vec3 v;
layout(location = 0) out vec4 c;
void main() { float length = length(v); c = vec4(length); }
"""
_COMPILERS = {"wgsl": "naga", "slang": "slangc", "directx": "dxc"}


def _accepted(target, code, stage):
    if not validators.command(_COMPILERS[target]):
        pytest.skip(f"no compiler for {target}")
    result = validators.validate("hlsl" if target == "directx" else target, code, stage)
    assert result.accepted, result.log


@pytest.mark.parametrize("target", _COMPILERS)
def test_locals_and_arguments_named_like_functions(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "float max_" in code or "var max_" in code
    # The counter of the loop, and the call beside it.
    assert "abs_1" in code and " abs(o" in code
    _accepted(target, code, "compute")


@pytest.mark.parametrize("target", _COMPILERS)
def test_a_glsl_variable_whose_initializer_calls_its_namesake(tmp_path, target):
    path = tmp_path / "k.frag"
    path.write_text(LENGTH)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    # WGSL declares the variable behind its initializer, as GLSL does.
    assert ("length_1" in code) == (target != "wgsl")
    _accepted(target, code, "fragment")


def test_metal_keeps_the_names_of_arguments(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "min [[buffer(1)]]" in code and "max [[buffer(2)]]" in code


_CALLS = {
    "bitcount": "popcount(u)",
    "bits_reversed": "reverse_bits(u)",
    "derivative": "dfdx(a)",
    "dot": "length_squared(float2(a, b))",
    "fraction": "fract(b)",
    "fused": "fma(a, b, 0.5f)",
    "leading": "clz(u)",
    "power": "powr(a, b)",
    "root": "rsqrt(a)",
    "rounded": "rint(a)",
    "saturated": "saturate(a)",
    "trailing": "ctz(u)",
    "unpacked": "unpack_unorm2x16_to_float(u).x",
}
# The names that the three languages give the functions of ``_CALLS``.
_NAMES = (
    "asfloat asuint clamp countOneBits countbits ddx dot dpdx exp2 firstLeadingBit firstTrailingBit firstbithigh "
    "firstbitlow floor frac inverseSqrt mad max min pow reverseBits reversebits round rsqrt unpack2x16unorm"
).split()


@pytest.mark.parametrize("target", _COMPILERS)
def test_locals_named_like_the_functions_of_the_target(tmp_path, target):
    """A local ``ddx`` hides HLSL's function of that name, which Metal's ``dfdx`` becomes."""
    lines = [f"  float {name} = a * {i}.0f;" for i, name in enumerate(_NAMES)]
    lines += [f"  sum += metal::{call};" for call in _CALLS.values()]
    lines += [f"  sum += {name};" for name in _NAMES]
    path = tmp_path / "k.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "fragment float4 f(float4 p [[position]]) {\n"
        "  float a = p.x, b = p.y, sum = 0; uint u = uint(p.x);\n"
        + "\n".join(lines)
        + "\n  return float4(sum);\n}\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    _accepted(target, code, "fragment")


@pytest.mark.parametrize("target", _COMPILERS)
def test_every_name_that_a_generator_gives_a_function_is_known(target):
    from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
    from crosstl.translator.codegen.slang_codegen import SlangCodeGen
    from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
    from crosstl.translator.semantics.function_shadows import written_names

    names = {
        "directx": lambda: HLSLCodeGen().function_map,
        "slang": lambda: SlangCodeGen().function_map,
        "wgsl": lambda: WGSLCodeGen.FUNCTION_NAME_MAP,
    }[target]()
    missing = {
        function: name
        for function, name in names.items()
        if function.isidentifier() and name not in written_names(function, target)
    }
    assert not missing
