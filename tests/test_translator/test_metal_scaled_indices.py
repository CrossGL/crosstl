"""CUDA nearest-neighbor indices must round twice before integer truncation."""

import itertools
import math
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
extern "C" __global__ void remap(const size_t* coords, const double* scales,
                                size_t* dst) {
    unsigned i = threadIdx.x;
    size_t x = coords[i];
    dst[i + 1] = static_cast<size_t>(x * scales[i]);
}
"""


def _same_indices(tmp_path, source):
    assert has_no_double(_translate(tmp_path, "cu", source))
    buffers = [
        # Mesa takes the ``float`` of a number for the number, so every value here is a ``float``.
        ("Q", [3, 7, 2**24 + 2, 2**40]),
        ("d", [0.5, 1 / 3, 2.0, 0.1]),
        ("Q", [9] * 5),
    ]
    assert_same_values(tmp_path, source, buffers, 4)


@pytest.mark.parametrize("integer", ["size_t", "uint64_t"])
def test_unsigned_scaled_index(tmp_path, integer):
    code = _translate(tmp_path, "cu", SOURCE.replace("size_t", integer))
    assert "const device uint64_t* scales" in code
    assert "uint64_t cgl_binary64_scaled_index(" in code
    assert "cgl_binary64_scaled_index(cgl_binary64_from_uint64_t(x), scales[i])" in code
    assert "double" not in code and "float(" not in code


@pytest.mark.parametrize(
    "expression",
    [
        "x * scales[i] + scales[i]",
        "scales[i] * scales[i]",
        "static_cast<float>(x) * scales[i]",
    ],
)
def test_other_double_arithmetic_uses_the_general_functions(tmp_path, expression):
    _same_indices(tmp_path, SOURCE.replace("x * scales[i]", expression))


def test_a_signed_cast_uses_the_general_functions(tmp_path):
    _same_indices(
        tmp_path, SOURCE.replace("static_cast<size_t>", "static_cast<int64_t>")
    )


def test_share_the_integer_conversion_with_a_store(tmp_path):
    source = SOURCE.replace("size_t* dst", "size_t* dst, double* copy").replace(
        "size_t x =", "copy[i] = coords[i]; size_t x ="
    )
    code = _translate(tmp_path, "cu", source)
    assert code.count("uint64_t cgl_binary64_from_uint64_t(") == 1
    assert "copy[i] = cgl_binary64_from_uint64_t(coords[i]);" in code


def test_keep_a_user_helper_with_the_same_name(tmp_path):
    source = """
    __device__ size_t cgl_binary64_scaled_index(size_t i, size_t j){return i+j;}
    """ + SOURCE.replace(
        "size_t x = coords[i]", "size_t x = cgl_binary64_scaled_index(coords[i], 1)"
    )
    code = _translate(tmp_path, "cu", source)
    assert "cgl_binary64_scaled_index(coords[i], 1)" in code
    assert (
        "cgl_binary64_scaled_index_1(cgl_binary64_from_uint64_t(x), scales[i])" in code
    )


@pytest.mark.parametrize("name", ["findMSB", "clz"])
def test_a_user_bit_count_helper_keeps_its_meaning(tmp_path, name):
    source = f"__device__ int {name}(unsigned i) {{return i;}}\n" + SOURCE.replace(
        "threadIdx.x", f"{name}(threadIdx.x)"
    )
    _same_indices(tmp_path, source)


def test_signed_indices_use_the_general_functions(tmp_path):
    _same_indices(tmp_path, SOURCE.replace("size_t x", "int64_t x"))


def _reference(index, scale):
    # PTX cvt.rn.f64.u64, mul.f64, cvt.rzi.u64.f64. Out-of-range
    # conversions have no portable C++ result, so check PTX's rules.
    value = float(index) * scale
    if math.isnan(value):
        return 1 << 63
    if value <= 0:
        return 0
    if value >= 1 << 64:
        return (1 << 64) - 1
    return int(value)


def _example():
    coordinates = [0, 1, 3, 49, 2**53 + 1, 2**53 + 3, 2**63 - 1, 2**64 - 1]
    scales = [
        0.0,
        -0.0,
        -1.0,
        float.fromhex("0x1p-1074"),
        float.fromhex("0x0.fffffffffffffp-1022"),
        1 / 3,
        1 / 49,
        0.5,
        float.fromhex("0x1.fffffffffffffp-1"),
        1.0,
        1.5,
        2.0,
        float(2**64),
        math.inf,
        -math.inf,
        math.nan,
    ]
    cases = list(itertools.product(coordinates, scales))
    words = f"<{len(cases)}Q"
    data = struct.pack(words, *(_reference(x, y) for x, y in cases))
    guard = bytes.fromhex("123456789abcdef0")
    buffers = {
        "coords": struct.pack(words, *(x for x, _ in cases)),
        "scales": struct.pack(f"<{len(cases)}d", *(y for _, y in cases)),
        "dst": guard + bytes([0xA5]) * len(data) + guard,
    }
    return len(cases), buffers, dict(buffers, dst=guard + data + guard)


def test_scaled_indices_on_metal(tmp_path):
    code = _translate(tmp_path, "cu", SOURCE)
    count, buffers, expected = _example()
    assert _run_metal(code, buffers, threads=count) == expected


def test_scaled_indices_on_vulkan(tmp_path):
    count, buffers, expected = _example()
    path = tmp_path / "remap.cu"
    path.write_text(SOURCE)
    target = ct._target_program(
        str(path),
        "metal",
        "cuda",
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [count, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
