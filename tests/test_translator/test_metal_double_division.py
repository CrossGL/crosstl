"""Check individual CUDA and HIP quotients at binary64 boundaries."""

import math
import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate

SOURCE = """
extern "C" __global__ void quotient(const double *a, const double *b, double *dst) {
    unsigned i = threadIdx.x + 1;
    double x = a[i];
    double y = b[i];
    dst[i] = x / y;
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_direct_quotient_keeps_word_buffers(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "const device uint64_t* a" in code and "device uint64_t* dst" in code
    assert "double" not in code and "float(" not in code
    assert "dst[i] = cgl_binary64_div(x, y);" in code
    assert "cgl_binary64_add(" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_share_helpers_only_within_the_same_operation(tmp_path, suffix):
    source = SOURCE.replace(
        "dst[i] = x / y;",
        """
        dst[i] = x / y;
        dst[i + 64] = y / x;
        dst[i + 128] = x * y;
        dst[i + 192] = x - y;
        """,
    )
    code = _translate(tmp_path, suffix, source)
    assert code.count("uint64_t cgl_binary64_div(") == 1
    assert "dst[i] = cgl_binary64_div(x, y);" in code
    assert "dst[i + 64] = cgl_binary64_div(y, x);" in code
    assert "dst[i + 128] = cgl_binary64_mul(x, y);" in code
    assert "dst[i + 192] = cgl_binary64_add(x, y, true);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_distinct_helper_and_operand_names(tmp_path, suffix):
    source = SOURCE.replace("double x =", "double cgl_binary64_div =").replace(
        "= x ", "= cgl_binary64_div "
    )
    code = _translate(tmp_path, suffix, source)
    assert "uint64_t cgl_binary64_div = a[i];" in code
    assert "cgl_binary64_div_1(cgl_binary64_div, y)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "expression",
    ["x / 1", "x / float(y)", "a[i] / b[i]", "x / y / x", "x / y - x", "x /= y"],
)
def test_refuse_unproven_operands_and_nested_division(tmp_path, suffix, expression):
    source = SOURCE.replace("x / y", expression)
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_refuse_a_conflicting_bit_search(tmp_path, suffix):
    user = "__device__ unsigned findMSB(unsigned v) { return v; }\n"
    source = user + SOURCE.replace("threadIdx.x", "findMSB(threadIdx.x)")
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


_SIGN = 1 << 63
_INF = 0x7FF0000000000000
_QUIET = 1 << 51


def _result(a, b):
    # Use host binary64 for numerical results, including the sign of zero.
    # A NaN result has no portable payload. Check the helper's deterministic
    # choice of the first NaN, quieted, or a quiet NaN for invalid division.
    for word in (a, b):
        if word & ~_SIGN > _INF:
            return word | _QUIET
    x, y = struct.unpack("<dd", struct.pack("<QQ", a, b))
    if y == 0:
        if x == 0:
            return _INF | _QUIET
        return _INF | ((a ^ b) & _SIGN)
    value = x / y
    if math.isnan(value):
        return _INF | _QUIET
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _example():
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
    # Exchange the operands and change the sign of one operand.
    pairs += [(b, a ^ _SIGN) for a, b in pairs]
    values = [_result(a, b) for a, b in pairs]
    guard = bytes.fromhex("64ab82a91d5ec703")
    left, right = zip(*pairs)
    buffers = {
        "a": guard + struct.pack("<64Q", *left) + guard,
        "b": guard + struct.pack("<64Q", *right) + guard,
        "dst": guard + b"\x93" * 512 + guard,
    }
    expected = guard + struct.pack("<64Q", *values) + guard
    return buffers, dict(buffers, dst=expected)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_division_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_metal_integer_program_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("quotient." + suffix)
    path.write_text(SOURCE)
    target = ct._target_program(
        str(path),
        "metal",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
