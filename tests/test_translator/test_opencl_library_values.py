"""Values of OpenCL C functions that CrossTL refused for the targets without a function of that name."""

from __future__ import annotations

import math
import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
PAIRS = [
    (5.0, 3.0),
    (-5.0, 3.0),
    (5.0, -3.0),
    (7.5, 5.0),
    (2.5, 1.0),
    (3.5, 1.0),
    (0.5, 1.0),
    (0.75, 1.0),
    (0.2, 1.0),
    (1000.0, 3.0),
    (-1000.0, 3.0),
    (1e30, 7.0),
    (1e-40, 3e-41),
    (6.25, math.inf),
    (0.0, 2.0),
    (255.0, 2.0),
]
KERNEL = """
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void run(__global const float2* in, __global float* out, __global int* bits) {
  for (int i = 0; i < 16; i++) {
    int q;
    out[i] = remquo(in[i].x, in[i].y, &q);
    bits[i] = q;
  }
  float2 x = (float2)(in[0].x - 7.5f, in[8].x + 3.0f);
  int2 s;
  vstore2(lgamma_r(x, &s), 0, out + 16);
  bits[16] = s.x;
  bits[17] = s.y;
  int n;
  out[18] = lgamma_r(in[6].x - 4.0f, bits + 18);
  out[19] = lgamma_r(-0.5f, &n);
  bits[19] = n;
  bits[20] = get_fence(out) == CLK_GLOBAL_MEM_FENCE;
  bits[21] = (to_private(&n) != 0) + 2 * (to_global(&n) != NULL) + 4 * (0 == to_local(&n));
}
"""


def _outputs(tmp_path, source, suffix, target, buffers):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(TARGETS[target])
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(TARGETS[target], code)
    assert assembly, code
    return _run(tmp_path, env, assembly, buffers)


def _quotient(x, y):
    """The sign and the low seven bits of the quotient of the operands' binary32 values, rounded to even."""
    x, y = struct.unpack("<2f", struct.pack("<2f", x, y))
    if math.isinf(y):
        return x, 0
    rest = math.remainder(x, y)
    # Python's integers hold the quotient exactly.
    top, bottom = (x.as_integer_ratio(), y.as_integer_ratio())
    exact = top[0] * bottom[1], top[1] * bottom[0]
    if exact[1] < 0:
        exact = -exact[0], -exact[1]
    size = abs(exact[0])
    whole, left = divmod(size, exact[1])
    if 2 * left > exact[1] or (2 * left == exact[1] and whole % 2):
        whole += 1
    whole &= 127
    return rest, -whole if exact[0] < 0 else whole


@pytest.mark.parametrize("target", TARGETS)
def test_results_through_pointers(tmp_path, target):
    values = [value for pair in PAIRS for value in pair]
    buffers = [struct.pack("<32f", *values), bytes(96), bytes(96)]
    _, out, bits = _outputs(tmp_path, KERNEL, ".cl", target, buffers)
    out = struct.unpack("<24f", out)
    bits = struct.unpack("<24i", bits)
    for index, pair in enumerate(PAIRS):
        rest, quotient = _quotient(*pair)
        if pair[0] != 1e-40:  # A target may flush subnormal operands.
            assert (out[index], bits[index]) == (rest, quotient), pair
    logarithms = [math.lgamma(x) for x in (-2.5, 3.2, -3.5, -0.5)]
    assert out[16:20] == pytest.approx(logarithms, rel=1e-5)
    assert bits[16:20] == (-1, 1, 1, -1)
    assert bits[20:22] == (1, 5)


CUDA = """
__global__ void run(const float* in, float* out) {
  for (int i = 0; i < 8; i++) {
    int q;
    float s, c;
    out[i] = remquof(in[i], 0.75f, &q);
    out[8 + i] = (float)q;
    sincospif(in[i], &s, &c);
    out[16 + i] = s;
    out[24 + i] = c;
  }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_float_spellings_of_cuda(tmp_path, target):
    values = [0.0, 0.25, 0.5, 1.0, -1.5, 2.25, -7.0, 10.125]
    buffers = [struct.pack("<8f", *values), bytes(128)]
    _, out = _outputs(tmp_path, CUDA, ".cu", target, buffers)
    out = struct.unpack("<32f", out)
    expected = [_quotient(value, 0.75) for value in values]
    assert out[:8] == tuple(rest for rest, _ in expected)
    assert out[8:16] == tuple(float(quotient) for _, quotient in expected)
    for first, function in ((16, math.sin), (24, math.cos)):
        turns = [function(math.pi * value) for value in values]
        assert out[first : first + 8] == pytest.approx(turns, abs=1e-6)


@pytest.mark.parametrize("operation", ("and", "or", "xor"))
@pytest.mark.parametrize("kind", ("", "non_uniform_"))
def test_bitwise_sub_group_reductions(tmp_path, operation, kind):
    path = tmp_path / "kernel.cl"
    call = f"sub_group_{kind}reduce_{operation}"
    path.write_text(
        f"__kernel void run(__global int* a, __global uint* b) {{ a[0] = {call}(a[1]); b[0] = {call}(b[1]); }}"
    )
    crossgl = crosstl.translate(str(path), "cgl", format_output=False)
    assert crossgl.count(f"subgroup{operation.capitalize()}(") == 2
    # DXC declares the bitwise wave functions for unsigned integers.
    hlsl = crosstl.translate(str(path), "directx", format_output=False)
    assert f"a[0] = ((int)(WaveActiveBit{operation.capitalize()}(" in hlsl


def test_conversions_to_the_space_of_a_pointer_are_the_pointer(tmp_path):
    path = tmp_path / "kernel.cl"
    source = "__kernel void run(__global float* o, __local float* l) {{ {} }}"
    body = "__local float* p = to_local(l); p[0] = 1.0f; barrier(get_fence(l)); o[0] = to_global(o)[1] + p[0];"
    path.write_text(source.format(body))
    text = crosstl.translate(str(path), "cgl", format_output=False)
    assert "to_" not in text and "get_fence" not in text
    path.write_text(source.format("__global float* p = to_global(l); p[0] = 1.0f;"))
    with pytest.raises(Exception, match="to_global"):
        crosstl.translate(str(path), "directx", format_output=False)
