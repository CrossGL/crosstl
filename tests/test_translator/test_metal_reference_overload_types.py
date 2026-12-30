"""The selected overload supplies the type of each Metal writeback temporary."""

import re
import struct

import pytest

import crosstl

from .test_byte_address_buffers import _run_metal

HALF = "__device__ void save(half& dst, float src) { dst = __float2half(src); }"
BFLOAT = "__device__ void save(__nv_bfloat16& dst, float src) { dst = __float2bfloat16(src); }"
KERNEL = """
extern "C" __global__ void update(half *a, __nv_bfloat16 *b, const float *x) {
    unsigned i = threadIdx.x;
    float f = x[i];
    save(a[i + 1], f);
    save(b[(size_t)i * 2 + 1], f);
}
"""


def _translate(tmp_path, suffix, overloads, kernel=KERNEL):
    source = "\n".join((*overloads, kernel))
    if suffix == "hip":
        source = source.replace("__nv_bfloat16", "__hip_bfloat16")
    path = tmp_path / ("overloads." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("overloads", [(HALF, BFLOAT), (BFLOAT, HALF)])
def test_resolve_the_call_before_copying_in_and_out(tmp_path, suffix, overloads):
    code = _translate(tmp_path, suffix, overloads)
    for name, scalar in (("a", "half"), ("b", "bfloat")):
        assert re.search(
            rf"{scalar} (\w+) = {name}\[(\w+)\];\s+"
            rf"save\(\1, f\);\s+{name}\[\2\] = \1;",
            code,
        )
    assert code.count("uint64_t(i) * 2 + 1") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_shorter_overload_can_precede_the_reference_pair(tmp_path, suffix):
    code = _translate(
        tmp_path, suffix, ("__device__ void save(float value) {}", HALF, BFLOAT)
    )
    assert re.search(r"half \w+ = a\[", code)
    assert re.search(r"bfloat \w+ = b\[", code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_reference_overloads_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, (HALF, BFLOAT))
    values = [(i - 32) * 0.125 for i in range(64)]
    values[6:10] = [-0.0, 512.0, -256.0, 2**-14]
    raw = struct.pack("<64f", *values)
    # All values are representable in both formats, with different bit patterns.
    guard = bytes.fromhex("3956")
    half = struct.pack("<64e", *values)
    bfloat = b"".join(struct.pack("<f", x)[2:] + guard for x in values)
    buffers = {
        "a": guard + b"\x55" * len(half) + guard,
        "b": guard + (b"\x55" * 2 + guard) * len(values),
        "x": raw,
    }
    assert _run_metal(code, buffers, threads=64) == dict(
        buffers, a=guard + half + guard, b=guard + bfloat
    )
