"""Check individual CUDA and HIP additions and subtractions at binary64 boundaries."""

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
extern "C" __global__ void addsub(const double *a, const double *b, double *dst) {
    unsigned i = threadIdx.x + 1;
    double x = a[i];
    double y = b[i];
    dst[i] = x + y;
    dst[i + 64] = x - y;
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_direct_stores_share_one_integer_helper(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "const device uint64_t* a" in code and "device uint64_t* dst" in code
    assert "double" not in code and "float(" not in code
    assert code.count("uint64_t cgl_binary64_add(") == 1
    assert "dst[i] = cgl_binary64_add(x, y, false);" in code
    assert "dst[i + 64] = cgl_binary64_add(x, y, true);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_helper_name_cannot_hide_an_operand(tmp_path, suffix):
    source = SOURCE.replace("double x =", "double cgl_binary64_add =").replace(
        "= x ", "= cgl_binary64_add "
    )
    code = _translate(tmp_path, suffix, source)
    assert "uint64_t cgl_binary64_add = a[i];" in code
    assert "cgl_binary64_add_1(cgl_binary64_add, y, false)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "expression",
    ["x + 1", "x - float(y)", "x + b[i]", "(x + y) - y", "x * y + x", "x += y"],
)
def test_leave_unproved_arithmetic_to_the_double_diagnostic(
    tmp_path, suffix, expression
):
    source = SOURCE.replace("x + y", expression)
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_keep_a_user_defined_bit_search_out_of_the_rounding_helper(tmp_path, suffix):
    user = "__device__ unsigned findMSB(unsigned v) { return v; }\n"
    source = user + SOURCE.replace("threadIdx.x", "findMSB(threadIdx.x)")
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_only_retry_the_selected_entry(tmp_path, suffix):
    product = SOURCE.replace("addsub", "product").replace("x + y", "x * y")
    unsupported = SOURCE.replace("addsub", "fused").replace("x + y", "x * y + x")
    kernels = SOURCE + product + unsupported
    code = _translate(tmp_path, suffix, kernels, "addsub")
    assert "cgl_binary64_add(" in code
    assert "cgl_binary64_mul(" not in code
    mixed = _translate(tmp_path, suffix, kernels, "product")
    assert "dst[i] = cgl_binary64_mul(x, y);" in mixed
    assert "dst[i + 64] = cgl_binary64_add(x, y, true);" in mixed
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, kernels, "fused")


_SIGN = 1 << 63
_INF = 0x7FF0000000000000
_QUIET = 1 << 51


def _result(a, b, subtract):
    # Use host binary64 for numerical results, including the sign of zero.
    # A NaN result has no portable payload. Check the helper's deterministic
    # choice of the first NaN, quieted, or a quiet NaN for opposing infinities.
    for word in (a, b):
        if word & ~_SIGN > _INF:
            return word | _QUIET
    x, y = struct.unpack("<dd", struct.pack("<QQ", a, b))
    value = x - y if subtract else x + y
    if math.isnan(value):
        return _INF | _QUIET
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _example():
    normal = 1 << 52
    one = 1023 << 52
    half_ulp = (1023 - 53) << 52
    quarter_ulp = (1023 - 54) << 52
    overflow = (1023 + 970) << 52
    # The predecessor of 1.0 is only half as far away as its successor.
    # Exercise the tie and its immediate neighbors on each side.
    pairs = [
        (0, 0),
        (0, _SIGN),
        (_SIGN, 0),
        (0, 1),
        (1, 1),
        (normal, 1),
        (normal - 1, 1),
        (normal, normal - 1),
        (normal + 1, normal),
        (one, one),
        (one, one - 1),
        (one, one + 1),
        (one, half_ulp - 1),
        (one, half_ulp),
        (one, half_ulp + 1),
        (one + 1, half_ulp),
        (one, quarter_ulp - 1),
        (one, quarter_ulp),
        (one, quarter_ulp + 1),
        (one, 1),
        (one, _SIGN | one),
        (one, _SIGN | (one - 1)),
        (_INF - 1, _INF - 1),
        (_INF - 1, overflow - 1),
        (_INF - 1, overflow),
        (_INF, one),
        (_INF, _INF),
        (_INF, _SIGN | _INF),
        (_INF + 5, one),
        (one, _INF + 7),
        (_INF | _QUIET | 13, _INF + 29),
        (one + normal - 1, half_ulp),
    ]
    pairs += [(b ^ _SIGN, a ^ _SIGN) for a, b in pairs]
    values = [_result(a, b, sub) for sub in (False, True) for a, b in pairs]
    guard = bytes.fromhex("64ab82a91d5ec703")
    left, right = zip(*pairs)
    buffers = {
        "a": guard + struct.pack("<64Q", *left) + guard,
        "b": guard + struct.pack("<64Q", *right) + guard,
        "dst": guard + b"\x93" * 1024 + guard,
    }
    expected = guard + struct.pack("<128Q", *values) + guard
    return buffers, dict(buffers, dst=expected)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_addition_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_metal_integer_program_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("arithmetic." + suffix)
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
