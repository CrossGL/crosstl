"""CUDA math and bit functions that CrossGL lacks are written out with the program (``backend/CUDA/math_functions.py``).

The expected values come from mpmath with 40 digits, or from Python's integers.
"""

import math

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = (
    "metal",
    "hlsl",
    "glsl",
    "vulkan",
    "wgsl",
    "slang",
    "rust",
    "mojo",
    "opencl",
)
ONE_OPERAND = {
    "erfcinvf": ((0.125, 1.0847875), (1.75, -0.8134198), (1e-30, 8.1486162)),
    "erfcxf": ((0.5, 0.6156903), (3.0, 0.1790012), (1e6, 5.6418958e-7)),
    "erfinvf": ((0.5, 0.4769363), (-0.99, -1.8213864), (1e-20, 8.8622693e-21)),
    "normcdff": ((0.0, 0.5), (-3.0, 0.0013498980), (1.5, 0.9331928)),
    "normcdfinvf": ((0.5, 0.0), (0.025, -1.9599640), (0.9, 1.2815516)),
    "rcbrtf": ((8.0, 0.5), (-0.001, -10.0), (1e30, 1e-10)),
    "cyl_bessel_i0f": ((0.0, 1.0), (2.0, 2.2795853), (-5.0, 27.239872)),
    "cyl_bessel_i1f": ((0.0, 0.0), (2.0, 1.5906369), (-5.0, -24.335642)),
}


def _values(tmp_path, expressions, operands):
    count = len(expressions)
    stores = " ".join(
        f"o[i * {count} + {place}] = {text};" for place, text in enumerate(expressions)
    )
    source = f"""__global__ void k(float* o, const float* a) {{
        int i = blockIdx.x; float x = a[i]; {stores} }}"""
    zeros = [0.0] * (count * len(operands))
    buffers = [("f", zeros), ("f", list(operands))]
    out = kernel_values(tmp_path, source, "vulkan", buffers, len(operands), ".cu")[0]
    return [out[place::count][: len(operands)] for place in range(count)]


@pytest.mark.parametrize("name", sorted(ONE_OPERAND))
def test_special_functions_have_their_values(tmp_path, name):
    operands, expected = zip(*ONE_OPERAND[name])
    (values,) = _values(tmp_path, [f"{name}(x)"], operands)
    for value, reference in zip(values, expected):
        assert math.isclose(value, reference, rel_tol=2e-5, abs_tol=1e-7)


def test_vector_norms_neither_overflow_nor_underflow(tmp_path):
    operands = (1.0, 1e25, 1e-25)
    texts = [
        "norm3df(x, 2.0f * x, 2.0f * x)",
        "norm4df(x, x, x, x)",
        "rnorm3df(x, 2.0f * x, 2.0f * x)",
        "rhypotf(3.0f * x, 4.0f * x)",
    ]
    norm3, norm4, reciprocal, hypotenuse = _values(tmp_path, texts, operands)
    for place, x in enumerate(operands):
        assert math.isclose(norm3[place], 3 * x, rel_tol=1e-6)
        assert math.isclose(norm4[place], 2 * x, rel_tol=1e-6)
        assert math.isclose(reciprocal[place], 1 / (3 * x), rel_tol=1e-6)
        assert math.isclose(hypotenuse[place], 1 / (5 * x), rel_tol=1e-6)


def test_bessel_functions_of_any_order(tmp_path):
    values = _values(tmp_path, ["jnf(3, x)", "jnf(10, x)", "ynf(3, x)"], (1.0, 12.0))
    expected = (
        (0.019563354, 0.19513694),
        (2.6306151e-10, 0.30047604),
        (-5.8215176, 0.12900610),
    )
    for column, references in zip(values, expected):
        for value, reference in zip(column, references):
            assert math.isclose(value, reference, rel_tol=2e-5, abs_tol=2e-7)


def test_rounding_to_integers_and_scaling(tmp_path):
    operands = (0.5, 1.5, 2.5, -2.5, -3.75)
    texts = ["(float)lrintf(x)", "(float)lroundf(x)", "scalbnf(x, 100)"]
    even, away, scaled = _values(tmp_path, texts, operands)
    assert even == [0.0, 2.0, 2.0, -2.0, -4.0]
    assert away == [1.0, 2.0, 3.0, -3.0, -4.0]
    assert scaled == [math.ldexp(x, 100) for x in operands]


def test_64_bit_counts_products_and_nth_set_bit(tmp_path):
    source = """__global__ void k(unsigned int* o, const unsigned int* a) {
        int i = blockIdx.x * 8;
        unsigned long long x = ((unsigned long long)a[1] << 32) | a[0];
        unsigned long long product = __umul64hi(x, x);
        o[i] = __popcll(x); o[i + 1] = __ffsll(x); o[i + 2] = (unsigned int)(__brevll(x) >> 32);
        o[i + 3] = (unsigned int)product; o[i + 4] = (unsigned int)(product >> 32);
        o[i + 5] = (unsigned int)__mulhi((int)a[1], 1 << 30);
        o[i + 6] = __fns(a[0], 0, 3); o[i + 7] = __fns(a[0], 31, -2); }"""
    low, high = 0x00F01230, 0x9ABC0001
    x = high << 32 | low
    product = x * x >> 64
    signed_high = high - (1 << 32)
    buffers = [("I", [0] * 8), ("I", [low, high])]
    out = kernel_values(tmp_path, source, "vulkan", buffers, 1, ".cu")[0]
    assert out[:8] == [
        bin(x).count("1"),
        5,
        int(f"{x:064b}"[::-1], 2) >> 32,
        product & 0xFFFFFFFF,
        product >> 32,
        (signed_high << 30 >> 32) & 0xFFFFFFFF,
        9,
        22,
    ]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_every_target_receives_the_definitions(tmp_path, target, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        """__global__ void k(float* o, const float* a, const unsigned int* b) {
            int i = threadIdx.x; float s, c; sincospif(a[i], &s, &c);
            o[i] = norm3df(s, c, a[i]) + erfinvf(a[i]) + normcdfinvf(a[i]) + scalbnf(a[i], 3);
            o[i + 64] = jnf(2, a[i]) + (float)lroundf(a[i]) + (float)__fns(b[i], 0, 2); }"""
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    for name in ("norm3df", "erfinvf", "normcdfinvf", "scalbnf", "jnf", "__fns"):
        assert f" {name}(" not in code
