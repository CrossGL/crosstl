"""CUDA and HIP explicitly pad a double buffer with a converted literal zero."""

import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate

SOURCE = """
extern "C" __global__ void pad(const double* src, double* dst) {
    unsigned i = threadIdx.x;
    unsigned lane = i % 8;
    if (lane == 0) dst[i+1] = static_cast<double>(0);
    else if (lane == 1) dst[i+1] = static_cast<double>(-0);
    else if (lane == 2) dst[i+1] = static_cast<double>(0.0);
    else if (lane == 3) dst[i+1] = static_cast<double>(-0.0);
    else if (lane == 4) dst[i+1] = static_cast<double>(-0.0f);
    else if (lane == 5) dst[i+1] = static_cast<double>(0ULL);
    else if (lane == 6) dst[i+1] = static_cast<double>(+0.0);
    else dst[i+1] = src[i];
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_zero_padding_keeps_the_double_stride(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "const device uint64_t* src" in code and "device uint64_t* dst" in code
    assert "double" not in code and "float(" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "argument", ["1", "-1", "0.5", "i", "i - i", "i * 0", "i ? 0 : 0", "!0"]
)
def test_a_value_beside_the_zeros_is_converted(tmp_path, suffix, argument):
    source = SOURCE.replace(
        "static_cast<double>(0ULL)", f"static_cast<double>({argument})"
    )
    assert has_no_double(_translate(tmp_path, suffix, source))
    buffers = [("d", [0.1 * i - 1 for i in range(8)]), ("d", [9.0] * 9)]
    assert_same_values(tmp_path, source, buffers, 8, "." + suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_user_function_named_like_a_constructor_is_called(tmp_path, suffix):
    source = """
    __device__ int f64(int x) { return x + 1; }
    extern "C" __global__ void pad(double* dst) {
        dst[threadIdx.x] = f64(0);
    }
    """
    assert has_no_double(_translate(tmp_path, suffix, source))
    assert_same_values(tmp_path, source, [("d", [9.0] * 2)], 2, "." + suffix)


def _example():
    negative_zero = 1 << 63
    words = [0x7FF0000000000001 + i for i in range(64)]
    words[7] = negative_zero
    words[15] = 0xFFF8000000000001
    words[23] = 0
    words[31] = 1
    words[39] = 0x7FF0000000000001
    words[47] = 0x7FF0000000000000
    words[55] = 0xFFF0000000000000
    words[63] = negative_zero + 1
    expected = [
        word if i % 8 == 7 else negative_zero if i % 8 in (3, 4) else 0
        for i, word in enumerate(words)
    ]
    guard = bytes.fromhex("123456789abcdef0")
    buffers = {
        "src": struct.pack("<64Q", *words),
        "dst": guard + bytes([0x55]) * 512 + guard,
    }
    return buffers, dict(buffers, dst=guard + struct.pack("<64Q", *expected) + guard)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_zero_padding_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_zero_padding_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("pad." + suffix)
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
