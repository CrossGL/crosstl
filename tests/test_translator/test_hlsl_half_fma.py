"""A half FMA rounds once, even where DXIL mad rounds through binary32."""

import numpy as np
import pytest

from tests.conformance import half_cases
from tests.test_translator.test_hlsl_exact_float_builtins import (
    CONFORMANCE,
    _compile_hlsl,
    _compute,
    _translate,
)
from tests.test_translator.test_memory_views import _results


def _metal():
    return (CONFORMANCE / "m_half_fma" / "src.metal").read_text()


def test_directx_half_fma_uses_the_single_rounding_helper(tmp_path):
    code = _translate(tmp_path, _metal(), suffix=".metal")
    assert "cgl_rule_builtin_fma_f16(x, y, z)" in code
    assert "mad(" not in code
    _compile_hlsl(tmp_path, code, "-enable-16bit-types", "-Gis")


def test_directx_half_fma_rounds_once(tmp_path):
    # Run the conformance triples in one invocation with a guarded output.
    with np.errstate(over="ignore"):
        inputs = half_cases.fma_inputs()
    expected = np.asarray(half_cases.fma_reference(inputs), dtype=np.float32)
    source = f"""#include <metal_stdlib>
using namespace metal;
kernel void fused(device const float* a [[buffer(0)]], device float* o [[buffer(1)]]) {{
    for (uint i = 0; i < {len(expected)}; i++) {{
        o[i] = float(fma(half(a[3 * i]), half(a[3 * i + 1]), half(a[3 * i + 2])));
    }}
}}
"""
    guard = [0x7F7F7F7F] * 32
    _, result = _results(
        tmp_path,
        "directx",
        source,
        ".metal",
        [inputs.view(np.uint32).tolist(), [0] * len(expected) + guard],
    )
    assert result == expected.view(np.uint32).tolist() + guard


@pytest.mark.parametrize("lanes", (2, 3, 4))
def test_directx_half_fma_evaluates_vector_arguments_once(tmp_path, lanes):
    source = _metal().replace(
        "kernel void",
        f"""
half{lanes} record(thread uint& count, half{lanes} value) {{ count++; return value; }}
kernel void""",
    )
    source = source.replace(
        "o[i] = float(fma(x, y, z));",
        f"""
    uint count = 0;
    half{lanes} v = fma(record(count, half{lanes}(x)), half{lanes}(y), half{lanes}(z));
    o[i] = float(v.x) + float(count);""",
    )
    code = _translate(tmp_path, source, suffix=".metal")
    assert code.count("record(count,") == 1
    assert f"cgl_rule_builtin_fma_f16_v{lanes}(record(" in code
    _compile_hlsl(tmp_path, code, "-enable-16bit-types")


def test_directx_half_fma_keeps_user_functions_and_binary32_calls(tmp_path):
    source = _metal().replace(
        "kernel void",
        "half fma(half x, half y, half z) { return x + y + z; }\nkernel void",
    )
    source = source.replace(
        "float(fma(x, y, z))",
        "float(::fma(x, y, z)) + metal::fma(float(x), float(y), float(z))",
    )
    code = _translate(tmp_path, source, suffix=".metal")
    assert "cgl_rule_builtin_fma" not in code
    assert "fma__metal_overload_" in code
    assert "mad(" in code
    _compile_hlsl(tmp_path, code, "-enable-16bit-types")


def test_directx_half_mad_remains_a_mad(tmp_path):
    shader = _compute(
        "o[i] = float(mad(h, h, h));", declarations="float16_t h = float16_t(a[i]);"
    )
    code = _translate(tmp_path, shader)
    assert "cgl_rule_builtin_fma" not in code
    assert "mad(h, h, h)" in code
    _compile_hlsl(tmp_path, code, "-enable-16bit-types")
