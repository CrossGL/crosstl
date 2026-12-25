"""``1ull << n`` has 64 bits in CUDA, HIP and OpenCL C, and keeps them in every target."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODY = """
  long e = 3l << s; ulong m = (1ul << s) - 1; ulong g = 5;
  g |= 1ul << s; g += 1l << s;
  o[0] = e >> 32; o[1] = m >> 32; o[2] = (uint)((1ul << s) >> 33); o[3] = 5000000000 >> (s - 10);
  o[4] = (1ul << s) == m + 1; o[5] = (0xfffffffful + s) >> 32; o[6] = g >> 32; o[7] = (1u << (s - 9)) >> 31;
"""
CUDA = "typedef unsigned long ulong;\n__global__ void k(uint* o, uint s) {" + BODY + "}"
SOURCES = {
    ".cu": CUDA,
    ".hip": CUDA,
    ".cl": "__kernel void k(__global uint* o, uint s) {" + BODY + "}",
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_values_of_shifted_64_bit_literals(tmp_path, suffix, target):
    buffers = [("I", [0] * 8), ("I", [40, 0, 0, 0])]
    values = kernel_values(
        tmp_path, SOURCES[suffix], target, buffers, 1, suffix=suffix
    )[0]
    # Computed by clang++ from the same source.
    assert list(values) == [768, 255, 128, 4, 1, 1, 512, 1]


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize(
    "target, signed, unsigned",
    [
        ("cgl", "(3l << s)", "(1ul << s)"),
        ("cuda", "(3ll << s)", "(1ull << s)"),
        ("hip", "(3ll << s)", "(1ull << s)"),
        ("slang", "3ll << s", "1ull << s"),
        ("rust", "(3i64 << ", "(1u64 << "),
        ("opencl", "(3L << ", "(1UL << "),
    ],
)
def test_literals_keep_their_width(tmp_path, suffix, target, signed, unsigned):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCES[suffix])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert signed in code and unsigned in code
