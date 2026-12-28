"""``half`` values beside wider ones in CUDA, HIP and Mojo output.

CUDA's and HIP's ``half`` converts to ``float`` and back, which makes ``half * float`` ambiguous, and Mojo converts neither
operand. C's rules compute in the wider type.
"""

import pytest

import crosstl
from tools.coverage import validators

OPERATORS = """#include <metal_stdlib>
using namespace metal;
float at(const device half* bias, float scale, uint i) { return scale * bias[i] + (i > 2 ? scale : bias[1]); }
kernel void sums(const device half* bias [[buffer(0)]], device float* out [[buffer(1)]], constant float& scale [[buffer(2)]], uint i [[thread_position_in_grid]]) { half b = bias[i]; int n = i;
 float x = b; x += b; x *= bias[2]; b *= scale; b += x;
 out[i] = at(bias, scale, i) + scale * b + scale * bias[i] + b * n + b * 2.0f + b * 2 + (i > 1 ? 1.0f : b) + max(scale, float(b)) + (b > scale ? 1 : 0) + (b < 0.5f) + -b * scale; }
"""
ASSIGNMENTS = """#include <metal_stdlib>
using namespace metal;
float g(float x) { return x; }
half h(float x) { return x; }
kernel void sums(const device half* bias [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) { half b = bias[i]; float x = b; int n = b; float y = n; half z = x; x = b; b = x; z = n; out[i] = bias[i]; out[i+1] = g(b) + h(x) + z; }
"""


def translate(tmp_path, source, target):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo", "opencl", "rust"])
@pytest.mark.parametrize("source", [OPERATORS, ASSIGNMENTS])
def test_mixed_values_compile(tmp_path, source, target):
    code = translate(tmp_path, source, target)
    if validators.missing(target):
        pytest.skip(f"needs the {target} compiler")
    verdict = validators.validate(target, code, "compute")
    assert verdict.accepted, verdict.log[-800:]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_operands_are_converted_to_the_wider_type(tmp_path, target):
    code = translate(tmp_path, OPERATORS, target)
    assert "(scale * float(bias[i]))" in code
    # The product of a compound assignment is rounded once, from float.
    assert "b = __float2half((float(b) * scale))" in code
    assert "x += float(b)" in code


def test_mojo_converts_what_it_stores(tmp_path):
    code = translate(tmp_path, ASSIGNMENTS, "mojo")
    assert "var x: Float32 = Float32(b)" in code
    assert "var z: Float16 = Float16(x)" in code
