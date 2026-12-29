"""CUDA and HIP reciprocal scaling retains the width of the numerator."""

import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.semantics.lower import RuleInexpressibleError

from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate

SOURCE = """
extern "C" __global__ void reciprocal(const size_t *x, const size_t *y, float *dst) {
    const unsigned i = threadIdx.x + 1;
    const size_t width = x[i];
    const size_t height = y[i];
    const size_t rotated = (width << 13) | (width >> 51);
    const float scale = 1.0 / (width * height);
    dst[i] = scale;
    dst[i + 64] = 1.0 / width;
    dst[i + 128] = 1.0 / rotated;
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("integer", ["size_t", "uint64_t"])
def test_integer_product_is_evaluated_once_at_original_width(tmp_path, suffix, integer):
    code = _translate(tmp_path, suffix, SOURCE.replace("size_t", integer))
    assert code.count("float cgl_binary64_reciprocal(") == 1
    assert "const device uint64_t* x" in code and "device float* dst" in code
    assert "float scale = cgl_binary64_reciprocal(width * height);" in code
    assert "dst[i + 64] = cgl_binary64_reciprocal(width);" in code
    assert "dst[i + 128] = cgl_binary64_reciprocal(rotated);" in code
    assert code.count("width * height") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("1.0 /", "1.0f /"),
        SOURCE.replace("1.0 /", "1.0F /"),
        SOURCE.replace("1.0 /", "2.0 /"),
        SOURCE.replace("1.0 /", "1 /"),
        SOURCE.replace("size_t", "int64_t"),
        SOURCE.replace("size_t", "unsigned").replace(">> 51", ">> 19"),
        SOURCE.replace("1.0 /", "1.0 *"),
    ],
)
def test_preserve_other_widths_and_operations(tmp_path, suffix, source):
    code = _translate(tmp_path, suffix, source)
    assert "cgl_binary64_reciprocal" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_helper_respects_local_names_and_shadowed_divisors(tmp_path, suffix):
    source = SOURCE.replace("rotated", "cgl_binary64_reciprocal").replace(
        "dst[i] = scale;",
        "{ unsigned width = i; dst[i] = 1.0 / width; }",
    )
    code = _translate(tmp_path, suffix, source)
    assert "dst[i] = 1.0 / width;" in code
    assert "dst[i + 64] = cgl_binary64_reciprocal_1(width);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("name", ["findMSB", "asfloat", "as_type"])
def test_user_code_never_supplies_a_rounding_builtin(tmp_path, suffix, name):
    source = f"__device__ unsigned {name}(unsigned x) {{ return x; }}\n"
    source += SOURCE.replace("threadIdx.x", f"{name}(threadIdx.x)")
    with pytest.raises(RuleInexpressibleError, match=name):
        _translate(tmp_path, suffix, source)


_MASK = (1 << 64) - 1


def _example():
    # On either side of a power of two, converting to float before
    # division can affect the rounded result. Include the endpoints of
    # the binary64 input rounding and the carry to exactly 2^64.
    left = [
        (1 << power) + delta
        for power in (1, 15, 24, 31, 32, 52, 53, 54, 63)
        for delta in (-2, -1, 0, 1, 2)
    ]
    left.extend(
        (
            7,
            11,
            16777219,
            2147483537,
            _MASK,
            _MASK - 1023,
            _MASK - 1024,
            _MASK - 1025,
            (1 << 63) + 1024,
            (1 << 63) + 3072,
        )
    )
    # These inputs put the binary64 reciprocal on a binary32 midpoint.
    # Direct rounding of the exact quotient would pick the other neighbor.
    left.extend(
        value + delta
        for value in (0x1FFFFFE000001F, 0x1FFFFFA0000120, 0x10000018000024)
        for delta in (-1, 0, 1)
    )
    right = [0, 1, 3, 5, 7, 9, 1 << 32, _MASK] * 8
    products = [a * b & _MASK for a, b in zip(left, right)]
    rotated = [(n << 13 & _MASK) | (n >> 51) for n in left]
    # Python float operations are binary64. Only the final pack narrows.
    values = [1.0 / float(n) if n else float("inf") for n in products + left + rotated]
    guard = bytes.fromhex("87920fba42ac5987")
    buffers = {
        "x": guard + struct.pack("<64Q", *left) + guard,
        "y": guard + struct.pack("<64Q", *right) + guard,
        "dst": guard[:4] + bytes([0x91]) * 768 + guard[:4],
    }
    expected = guard[:4] + struct.pack("<192f", *values) + guard[:4]
    return buffers, dict(buffers, dst=expected)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_integer_reciprocal_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_metal_integer_program_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("reciprocal." + suffix)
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
