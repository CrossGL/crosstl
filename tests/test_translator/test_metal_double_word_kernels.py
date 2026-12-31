"""CUDA and HIP kernels where doubles and full-width integers share a word type."""

import math
import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused
from crosstl.translator.semantics.software_doubles import (
    DoubleUnsupportedError,
    compute_doubles_in_integers,
)

from .double_values import has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_addition import _example as _addition_buffers
from .test_metal_double_conversions import _translate

_DISPATCH = """
__device__ unsigned long long choose(unsigned long long x, unsigned long long y) {
    return x ^ y;
}
__device__ double choose(double x, double y) {
    return fmax(x, y);
}

extern "C" __global__ void pick(
    const unsigned long long *bits, const double *lhs, const double *rhs,
    unsigned long long *words, double *maximum
) {
    unsigned i = threadIdx.x + 1;
    unsigned long long x = bits[i];
    unsigned long long y = bits[65 - i];
    double a = lhs[i];
    double b = rhs[i];
    words[i] = choose(x, y);
    maximum[i] = choose(a, b);
}
"""

_WITH_SINK = """
__device__ void save(double value, double *out, unsigned index) {
    out[index] = value;
}
""" + _DISPATCH.replace("maximum[i] = choose(a, b);", "save(choose(a, b), maximum, i);")

_OVERLOADED_SINK = (
    "__device__ void save(unsigned x, unsigned *p, unsigned i) { p[i] = x; }\n"
    + _WITH_SINK
)

_ACCUMULATE = """
extern "C" __global__ void accumulate(const double *a, const double *b, double *dst) {
    const unsigned i = threadIdx.x + 1;
    const unsigned k = i + 64;
    dst[i] = a[i];
    dst[k] = a[i];
    dst[i] += b[i];
    dst[k] -= b[i];
}
"""

_MULTIPLY = """
extern "C" __global__ void product(const double *a, const double *b, double *dst) {
    unsigned i = threadIdx.x + 1;
    double x = a[i];
    double y = b[i];
    dst[i] = x * y;
}
"""

_DIVIDE = """
extern "C" __global__ void quotient(const double *a, const double *b, double *dst) {
    unsigned i = threadIdx.x + 1;
    double x = a[i];
    double y = b[i];
    dst[i] = x / y;
}
"""


def _dispatch_buffers():
    bits = [i * 0x1010000070171 ^ (i % 2) << 63 for i in range(64)]
    a = [i - 32.75 for i in range(64)]
    b = [(2 * i - 31) / 13 for i in range(64)]
    guard = bytes.fromhex("4e87f113af482b95")

    def guarded(fmt, values):
        return guard + struct.pack("<64" + fmt, *values) + guard

    buffers = {
        "bits": guarded("Q", bits),
        "lhs": guarded("d", a),
        "rhs": guarded("d", b),
        "words": guard + b"\x35" * 512 + guard,
        "maximum": guard + b"\x43" * 512 + guard,
    }
    return buffers, dict(
        buffers,
        words=guarded("Q", [x ^ y for x, y in zip(bits, reversed(bits))]),
        maximum=guarded("d", list(map(max, a, b))),
    )


_SIGN = 1 << 63

_INF = 0x7FF0000000000000

_QUIET = 1 << 51


def _result(a, b, divide):
    # Use host binary64 for numerical results, including the sign of zero.
    # A NaN result has no portable payload. Check the helper's deterministic
    # choice of the first NaN, quieted, or a quiet NaN for an invalid operation.
    for word in (a, b):
        if word & ~_SIGN > _INF:
            return word | _QUIET
    x, y = struct.unpack("<dd", struct.pack("<QQ", a, b))
    if divide and y == 0:
        if x == 0:
            return _INF | _QUIET
        return _INF | ((a ^ b) & _SIGN)
    value = x / y if divide else x * y
    if math.isnan(value):
        return _INF | _QUIET
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _product_buffers():
    normal = 1 << 52
    one = 1023 << 52
    half = one - normal
    one_and_half = one + normal // 2
    large = _INF - 1
    pairs = [
        (0, 0),
        (0, _SIGN),
        (0, one),
        (0, _INF),
        (1, 1),
        (1, half - 1),
        (1, half),
        (1, half + 1),
        (1, one_and_half),
        (1, large),
        (normal - 1, one),
        (normal - 1, large),
        (normal, one - 1),
        (normal, half),
        (normal, half - 1),
        (normal, half + 1),
        (normal + 1, half),
        (normal + 3, half),
        (one, one),
        (one + 1, one_and_half - 1),
        (one + 1, one_and_half),
        (one + 1, one_and_half + 1),
        (one + 3, one_and_half),
        (one - 1, one + 1),
        (large, one),
        (large, one + 1),
        (large, large),
        (_INF, one),
        (_INF, _INF),
        (_INF + 5, one),
        (one, _INF + 7),
        (_INF | _QUIET | 13, _INF + 29),
    ]
    return _buffers(pairs, divide=False)


def _quotient_buffers():
    normal = 1 << 52
    one = 1023 << 52
    two = one + normal
    three = two + normal // 2
    large = _INF - 1
    pairs = [
        (0, 0),
        (0, _SIGN),
        (0, one),
        (0, _INF),
        (one, _INF),
        (one, 0),
        (_INF, 0),
        (_INF, _INF),
        (_INF, one),
        (1, 1),
        (1, two),
        (1, two - 1),
        (1, two + 1),
        (_SIGN | 1, two),
        (3, two),
        (5, two),
        # All four trial digits overestimate the quotient for this pair.
        (normal - 1, 2 * normal - 1),
        (normal, one + 1),
        (normal, one - 1),
        (normal, two),
        (normal + 1, two),
        (normal + 3, two),
        (one, three),
        (one - 1, one + 1),
        (one + 1, one - 1),
        (large, one),
        (large, one - 1),
        (large, normal),
        (large, large),
        (_INF + 5, one),
        (one, _INF + 7),
        (_INF | _QUIET | 13, _INF + 29),
    ]
    return _buffers(pairs, divide=True)


def _buffers(pairs, divide):
    # Exchange the operands and change the sign of one operand.
    pairs += [(b, a ^ _SIGN) for a, b in pairs]
    values = [_result(a, b, divide) for a, b in pairs]
    guard = bytes.fromhex("64ab82a91d5ec703")
    left, right = zip(*pairs)
    buffers = {
        "a": guard + struct.pack("<64Q", *left) + guard,
        "b": guard + struct.pack("<64Q", *right) + guard,
        "dst": guard + b"\x93" * 512 + guard,
    }
    expected = guard + struct.pack("<64Q", *values) + guard
    return buffers, dict(buffers, dst=expected)


_KERNELS = pytest.mark.parametrize(
    "source, example",
    [
        pytest.param(_DISPATCH, _dispatch_buffers, id="direct"),
        pytest.param(_WITH_SINK, _dispatch_buffers, id="void-helper"),
        pytest.param(_OVERLOADED_SINK, _dispatch_buffers, id="overloaded-void-helper"),
        pytest.param(_ACCUMULATE, _addition_buffers, id="accumulation"),
        pytest.param(_MULTIPLY, _product_buffers, id="multiplication"),
        pytest.param(_DIVIDE, _quotient_buffers, id="division"),
    ],
)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@_KERNELS
def test_word_kernels_on_metal(tmp_path, suffix, source, example):
    code = _translate(tmp_path, suffix, source)
    assert has_no_double(code)
    buffers, expected = example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@_KERNELS
def test_word_kernels_on_vulkan(tmp_path, suffix, source, example):
    _check_vulkan(tmp_path, suffix, source, 64, *example())


def _program(tmp_path, suffix, source, threads, *, imported_only=False):
    path = tmp_path / ("arithmetic." + suffix)
    path.write_text(source)
    return ct._target_program(
        str(path),
        "metal",
        "cuda" if suffix == "cu" else "hip",
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [threads, 1, 1]},
        entry_point=None,
        imported_only=imported_only,
    ).program


def _check_vulkan(tmp_path, suffix, source, threads, buffers, expected):
    program = _program(tmp_path, suffix, source, threads)
    assembly = get_codegen("vulkan").generate(program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_keep_diagnostics_for_unresolved_double_stores(tmp_path, suffix):
    # Neither conversion from unsigned to int or long long is better.
    # An unresolved overload with double arguments fails during double lowering.
    # Other unresolved pointer overloads reach address-space inference.
    def ambiguous(typ, call):
        helpers = f"""
        __device__ void save({typ} x, {typ} *p, int i) {{ p[i] = -x; }}
        __device__ void save({typ} x, {typ} *p, long long i) {{ p[i] = x; }}
        """
        return helpers + _DISPATCH.replace("maximum[i] = choose(a, b);", call)

    with pytest.raises(MetalLoweringRefused, match="matches no single overload"):
        _translate(
            tmp_path, suffix, ambiguous("unsigned long long", "save(x, words, i);")
        )
    with pytest.raises(DoubleUnsupportedError, match="overloaded 'save'"):
        _translate(tmp_path, suffix, ambiguous("double", "save(a, maximum, i);"))
    effect = _ACCUMULATE.replace("dst[i] += b[i];", "unsigned j = i; dst[j++] += b[i];")
    # An earlier pass can save the address. If it reaches arithmetic
    # lowering still effectful, the read and write must not repeat it.
    raw = _program(tmp_path, suffix, effect, 64, imported_only=True)
    with pytest.raises(DoubleUnsupportedError, match="address has side effects"):
        compute_doubles_in_integers(raw, "metal", "cuda" if suffix == "cu" else "hip")
