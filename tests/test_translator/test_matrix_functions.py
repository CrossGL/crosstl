"""HLSL's componentwise functions, comparisons and choices of whole matrices give the values of Direct3D everywhere."""

import math

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tools.coverage import validators

TARGETS = ["directx", "opengl", "vulkan", "wgsl", "slang"]
PROGRAM = """StructuredBuffer<int> a : register(t0); RWStructuredBuffer<float> o : register(u1);
float3x2 rows(int last) { return float3x2(1, 2, 3, 4, 5, last); }
[numthreads(1, 1, 1)] void main() {
    float3x2 q = rows(a[0]); float s = a[1]; bool yes = a[1] > 2;
    BODY
}
"""
# The rows of q are (1, 2), (3, 4) and (5, 6), and s is 3.
STATEMENTS = {
    "functions": (
        """o[0] = max(q, 3)[0][1] + min(3, q)[2][1]; o[1] = abs(-q)[1][0]; o[2] = lerp(q, 0, 0.5)[2][0];
        o[3] = clamp(q, 2, q * 0.5)[2][1] + fmod(q, 4)[2][1]; o[4] = pow(q, 2)[1][0]; o[5] = step(3, q)[1][0];
        o[6] = sign(-q)[2][1]; o[7] = saturate(q / 4)[0][1] + frac(q / 4)[2][0] + rcp(q)[0][0];""",
        [3 + 3, 3, 2.5, 3 + 2, 9, 1, -1, 0.5 + 0.25 + 1],
    ),
    "nested": (
        """o[0] = max(q * q, 20)[2][0]; o[1] = max(abs(q), sin(q))[2][1]; o[2] = mad(q, q, q)[2][1];
        o[3] = mad(q, 2, 1)[1][0]; o[4] = trunc(sqrt(q * q + 0.5))[1][1]; o[5] = atan2(q, q)[2][0];
        o[6] = floor(q * 1.3)[1][0]; o[7] = smoothstep(0, 10, q)[2][0];""",
        [25, 6, 42, 7, 4, math.pi / 4, 3, 0.5],
    ),
    "choices": (
        """o[0] = (yes ? q : 0)[2][1]; o[1] = (yes ? s : q)[2][1]; o[2] = select(!yes, q, s)[1][1];
        q = yes ? 0 : q; o[3] = q[1][0]; q = rows(a[0]); q = yes ? q : 1; o[4] = q[2][0];""",
        [6, 3, 3, 0, 5, 0, 0, 0],
    ),
    "tests": (
        """o[0] = any(isnan(q)) + 2 * all(isfinite(q)) + 4 * any(isinf(q)); q[1][0] /= s - 3;
        o[1] = any(isinf(q)) + 2 * all(isfinite(q)); q = rows(a[0]); o[2] = all(abs(-q) > 0) + 2 * any(max(q, 5) > 5);
        o[3] = all(q) + 2 * any(q - q); bool3x2 b = q > 3; o[4] = b[2][1] + b[0][1] * 2 + b[1][1] * 4;
        q = select(q > 3, q, 1); o[5] = q[0].x + q[2].x; o[6] = (q * 2 == q + q)[1][0];""",
        [2, 1, 3, 1, 5, 6, 1, 0],
    ),
    "integers": (
        """int2x2 m = int2x2(1, -2, 3, a[0]); o[0] = abs(m)[0][1]; o[1] = max(m, 2)[0][0] * 10 + max(m, 2)[1][0];
        o[2] = min(m, 2)[0][1]; o[3] = clamp(m, 0, 2)[1][0];""",
        [2, 23, -2, 2, 0, 0, 0, 0],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", STATEMENTS)
def test_hlsl_matrices(tmp_path, name, target):
    body, expected = STATEMENTS[name]
    path = tmp_path / "matrices.hlsl"
    path.write_text(PROGRAM.replace("BODY", body), encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    buffers = [("i", [6, 3]), ("f", [0.0] * 8)]
    layout = target == "directx"
    if layout and name == "tests":
        # DXC compares matrices for Direct3D only, not for the SPIR-V that this test runs.
        if not validators.available("hlsl"):
            pytest.skip("no HLSL compiler")
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log
        return
    values = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1, layout)[1]
    assert values == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("target", TARGETS)
def test_msad4_masks_the_bytes_of_the_reference(tmp_path, target):
    # A reference byte of 0 is left out of the sums.
    path = tmp_path / "msad4.hlsl"
    path.write_text(
        """StructuredBuffer<uint> a : register(t0); RWStructuredBuffer<uint> o : register(u1);
        [numthreads(1, 1, 1)] void main() {
            uint4 sums = msad4(a[0], uint2(a[1], a[2]), uint4(1, 2, 3, 4));
            for (int i = 0; i < 4; i++) o[i] = sums[i];
        }""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), target, format_output=False)
    words = [0x01020304, 0x05060708, 0x01010101]
    buffers = [("I", words), ("I", [0] * 4)]
    layout = target == "directx"
    values = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1, layout)[1]
    reference = words[0].to_bytes(4, "little")
    source = b"".join(word.to_bytes(4, "little") for word in words[1:])
    expected = [
        first + 1 + sum(abs(r - s) for r, s in zip(reference, source[first:]) if r)
        for first in range(4)
    ]
    if target != "directx":  # DXC's SPIR-V back end computes its own msad4 wrongly.
        assert values == expected


ORDER = """StructuredBuffer<int> a : register(t0); RWStructuredBuffer<int> o : register(u1);
int join(int2 x, int y) { return x.x * 100 + x.y * 10 + y; }
[numthreads(1, 1, 1)] void main() {
    int k = a[0]; o[0] = --k * 10 + k--; o[1] = k;
    k = a[0]; o[2] = k + k++ * 10 + k * 100;
    k = a[0]; o[3] = join(int2(k, k + 1), k++) + k * 1000;
    k = a[0]; o[4] = max(k, k += 3) + k;
    k = a[0]; o[5] = k * 10 + (k = 3); k = a[0]; o[6] = (k = 3) + k * 10;
    k = a[0]; o[7] = k - (k > 3 ? k-- : 0) + k;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_operands_are_read_before_a_later_one_changes_them(tmp_path, target):
    buffers = [("i", [5]), ("i", [0] * 8)]
    values = kernel_values(
        tmp_path, ORDER, target, buffers, 1, ".hlsl", target == "directx"
    )[1]
    assert values == [44, 3, 5 + 50 + 600, 6565, 16, 53, 33, 4]
