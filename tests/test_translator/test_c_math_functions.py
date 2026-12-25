"""C's math functions of CUDA and HIP programs, in the targets that lack them."""

import math
import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SINGLE = "cbrtf erff erfcf expm1f log1pf lgammaf tgammaf logbf j0f j1f y0f y1f".split()
TARGETS = ["directx", "opengl", "vulkan", "metal", "wgsl", "slang", "rust", "mojo"]

BESSEL = """
extern "C" __global__ void probe(const float* values, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = values[i];
    out[5 * i] = j0f(x);
    out[5 * i + 1] = j1f(x);
    out[5 * i + 2] = y0f(x);
    out[5 * i + 3] = y1f(x);
    out[5 * i + 4] = logbf(x);
}
"""
# x: J0, J1, Y0 and Y1 of the binary32 value, from an independent binary64 implementation.
BESSEL_VALUES = {
    0.0010000000474974513: [
        0.99999975,
        0.000499999961249,
        -4.47141658114,
        -636.622136993,
    ],
    0.5: [0.938469807241, 0.242268457675, -0.444518733507, -1.47147239267],
    1.0: [0.765197686558, 0.440050585745, 0.0882569642157, -0.7812128213],
    1.75: [0.369032530185, 0.580156197639, 0.465492628647, -0.253972985946],
    2.0: [0.223890779141, 0.576724807757, 0.51037567265, -0.107032431541],
    2.5: [-0.0483837764682, 0.497094102464, 0.498070359615, 0.145918137967],
    5.5: [-0.00684386941782, -0.341438215429, -0.339480592882, -0.0237582389564],
    10.25: [-0.248975779783, -0.0190204556969, -0.00689527383875, 0.248932225007],
    33.0: [0.0972706722355, 0.100619649115, 0.0991348255209, -0.0957801224197],
    1000.5: [0.0194865599871, 0.0160277153732, 0.0160179749646, -0.0194785574375],
}

DOUBLE = """
extern "C" __global__ void probe(const float* values, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double x = values[i];
    out[2 * i] = (float)(expm1(x) * 1000.0);
    out[2 * i + 1] = (float)(log1p(x) * 1000.0);
}
"""


def translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_the_single_precision_names_reach_no_target_that_lacks_them(tmp_path, target):
    calls = " + ".join(f"{name}(x)" for name in SINGLE)
    code = translate(
        tmp_path,
        f"""extern "C" __global__ void probe(float* out) {{
    float x = out[threadIdx.x];
    out[threadIdx.x] = {calls} + hypotf(x, 2.0f) + remainderf(x, 3.0f);
}}""",
        target,
    )
    for name in (*SINGLE, "hypotf", "remainderf"):
        assert not re.search(rf"(?<!\w){name}\(", code), name


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_bessel_functions_and_logb_compute_their_values(tmp_path, target):
    inputs = [*BESSEL_VALUES, 0.0, math.inf]
    buffers = [("f", inputs), ("f", [7.0] * (5 * len(inputs)))]
    out = kernel_values(tmp_path, BESSEL, target, buffers, len(inputs), ".cu")[1]
    rows = [out[5 * i : 5 * i + 5] for i in range(len(inputs))]
    for (x, expected), row in zip(BESSEL_VALUES.items(), rows):
        assert row[:4] == pytest.approx(expected, rel=1e-6, abs=3e-7), x
        assert row[4] == math.frexp(x)[1] - 1, x
    assert rows[-2] == [1.0, 0.0, -math.inf, -math.inf, -math.inf]
    assert rows[-1] == [0.0, 0.0, 0.0, 0.0, math.inf]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang"])
def test_double_expm1_and_log1p_keep_small_operands(tmp_path, target):
    inputs = [1e-6, -0.25, 3.5, 0.0]
    buffers = [("f", inputs), ("f", [7.0] * 8)]
    out = kernel_values(tmp_path, DOUBLE, target, buffers, len(inputs), ".cu")[1]
    expected = [
        1000.0 * function(x) for x in inputs for function in (math.expm1, math.log1p)
    ]
    assert out == pytest.approx(expected, rel=2e-7)


@pytest.mark.parametrize("target", ["opengl", "wgsl", "rust", "mojo", "cuda"])
@pytest.mark.parametrize(
    "argument, bits",
    [('""', 0x7FC00000), ('"0x12"', 0x7FC00012), ('"012"', 0x7FC0000A)],
)
def test_nanf_is_the_quiet_nan_with_its_payload(tmp_path, target, argument, bits):
    source = f'extern "C" __global__ void probe(float* out) {{ out[threadIdx.x] = nanf({argument}); }}'
    assert re.search(rf"{bits}|{bits:#x}", translate(tmp_path, source, target), re.I)


@pytest.mark.parametrize("target", ["rust", "mojo", "opencl"])
def test_metal_fabs_is_the_absolute_value(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device float4* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] = fabs(v[i]); }
"""
    assert "abs(" in translate(tmp_path, source, target, ".metal")
