"""The default CUDA/HIP rounding points survive integer implementation of doubles."""

import struct

import pytest

import crosstl

from .double_values import ONE, values

# The product first rounds to 1, infinity, or zero if computed in isolation.
# Rounding after addition instead produces -2^-54, DBL_MAX, or 2^-1073.
_MAX = float.fromhex("0x1.fffffffffffffp+1023")
CASES = [
    (1 + 2**-27, 1 - 2**-27, -1.0, -(2**-54)),
    (_MAX, 2.0, -_MAX, _MAX),
    (5e-324, 0.5, 5e-324, 1e-323),
    (-0.0, 1.0, -0.0, -0.0),
]
KERNEL = """
extern "C" __global__ void k(const double* a, double* out) {
    unsigned i = blockIdx.x;
    double x = a[3*i], y = a[3*i+1], z = a[3*i+2];
    out[i] = x*y + z;
}
"""


def _check(tmp_path, suffix, target, body, expected):
    source = KERNEL.replace("out[i] = x*y + z;", body)
    inputs = [value for row in CASES for value in row[:3]]
    words = [struct.unpack("<Q", struct.pack("<d", x))[0] for x in expected]
    buffers = [("d", inputs), ("Q", [42] * (len(words) + 1))]
    found = values(tmp_path, source, target, buffers, len(CASES), suffix)
    assert found == [inputs, words + [42]]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "target, body",
    [
        ("metal", "out[i] = x*y + z;"),
        ("gles", "double sum = z; sum += x*y; out[i] = sum;"),
        ("wgsl", "out[i] = x*y - (-z);"),
    ],
)
def test_round_after_adding_the_product(tmp_path, suffix, target, body):
    _check(tmp_path, suffix, target, body, [row[-1] for row in CASES])


def test_subtract_the_product(tmp_path):
    _check(
        tmp_path,
        ".cu",
        "metal",
        "out[i] = (-z) - x*y;",
        [-row[-1] for row in CASES],
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_precise_function_keeps_the_split_pair_and_explicit_fma(tmp_path, suffix):
    # The importer marks this whole function @precise. Only an explicit
    # fused operation may round once inside it.
    body = """
    out[3*i] = __dadd_rn(__dmul_rn(x, y), z);
    out[3*i+1] = x*y + z;
    out[3*i+2] = __fma_rn(x, y, z);
    """
    expected = []
    for x, y, z, fused in CASES:
        split = x * y + z
        expected.extend([split, split, fused])
    _check(tmp_path, suffix, "metal", body, expected)


@pytest.mark.parametrize(
    "expression",
    ["(float)x * (float)y + z", "x * (y++) + z"],
)
def test_leave_narrow_or_effectful_products_separate(tmp_path, expression):
    path = tmp_path / "input.cu"
    path.write_text(KERNEL.replace("x*y + z", expression))
    code = crosstl.translate(str(path), "metal", format_output=False, **ONE)
    assert "cgl_double_fma(" not in code
    assert "cgl_double_add(" in code
