"""Match IEEE-754 comparisons when a Metal kernel carries binary64 as raw bits."""

import itertools
import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_copies import _translate

SOURCE = """
extern "C" __global__ void compare(const double* a, const double* b, unsigned* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = (a[i] < b[i] ? 1u : 0u) | (a[i] <= b[i] ? 2u : 0u)
             | (a[i] > b[i] ? 4u : 0u) | (a[i] >= b[i] ? 8u : 0u)
             | (a[i] == b[i] ? 16u : 0u) | (a[i] != b[i] ? 32u : 0u);
}
"""


def _kernel(body):
    return SOURCE.split("out[i]")[0] + body + "\n}"


LOCAL_SOURCE = _kernel("""
    double x = a[i];
    double y = b[i];
    out[i] = (x < y ? 1u : 0u) | (x <= y ? 2u : 0u)
             | (x > y ? 4u : 0u) | (x >= y ? 8u : 0u)
             | (x == y ? 16u : 0u) | (x != y ? 32u : 0u);
    """)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_only_three_helpers_for_six_relations(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert code.count("bool cgl_binary64_") == 3
    for operator in ("lt", "le", "eq"):
        assert f"cgl_binary64_{operator}(a[i], b[i])" in code
    for operator in ("lt", "le"):
        assert f"cgl_binary64_{operator}(b[i], a[i])" in code
    assert "!cgl_binary64_eq(a[i], b[i])" in code
    assert "double" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_row_pointer_and_integer_comparison_remain_distinct(tmp_path, suffix):
    body = """
    const double* row = a + i * 2;
    unsigned cgl_binary64_lt = i;
    if (i < 4u) out[i] = row[0] < row[1] ? cgl_binary64_lt : 0u;
    """
    code = _translate(tmp_path, suffix, _kernel(body))
    assert "const device uint64_t* row = a + i * 2;" in code
    assert "if (i < 4u)" in code
    assert "bool cgl_binary64_lt_1(" in code
    assert "cgl_binary64_lt_1(row[0], row[1]) ? cgl_binary64_lt : 0u" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_nested_comparison_evaluates_index_once(tmp_path, suffix):
    body = """
    unsigned j = i;
    out[i] = (a[j++] > b[0] ? a[i] : b[i]) == b[0] ? j : 0u;
    """
    code = _translate(tmp_path, suffix, _kernel(body))
    assert code.count("j++") == 1
    assert "cgl_binary64_eq(cgl_binary64_lt(b[0], a[j++]) ? a[i] : b[i], b[0])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("operand", ["0", "0.5", "(float)b[i]", "b[i] + a[i]"])
def test_mixed_or_arithmetic_operands_compare_in_integers(tmp_path, suffix, operand):
    source = _kernel(f"out[i] = a[i] == b[i] && a[i] < {operand} ? 1u : 0u;")
    assert has_no_double(_translate(tmp_path, suffix, source))
    # Mesa takes the ``float`` of a ``double`` for the ``double``, so every value here is a ``float``.
    a = [-1.0, -0.0, 0.25, 0.125, 2.0, float("nan"), -(2.0**-100), float("inf")]
    b = [-1.0, 0.0, 0.25, 0.125, 3.0, float("nan"), -(2.0**-100), float("inf")]
    buffers = [("d", a), ("d", b), ("I", [9] * 8)]
    assert_same_values(tmp_path, source, buffers, 8, "." + suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_local_copy_keeps_scope_and_reads_the_buffer_once(tmp_path, suffix):
    body = """
    unsigned j = i;
    const double x = a[j++];
    {
        unsigned x = i;
        out[2*i+1] = x + 1;
    }
    double cgl_binary64_eq = b[i];
    out[2*i] = x == cgl_binary64_eq;
    """
    code = _translate(tmp_path, suffix, _kernel(body))
    assert code.count("a[j++]") == 1
    assert "uint64_t x = a[j++];" in code
    assert "uint x = i;" in code
    assert "uint64_t cgl_binary64_eq = b[i];" in code
    assert "cgl_binary64_eq_1(x, cgl_binary64_eq)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "body",
    [
        "double x = i; out[i] = x < b[i];",
        "double x = a[i]; x = b[i]; out[i] = x == a[i];",
        "double x = a[i]; x += b[i]; out[i] = x == a[i];",
        "double x = a[i]; out[i] = x++ == b[i];",
        "double x = a[i]; out[i] = x < i;",
        "double x = a[i]; double* p = &x; p[0] = b[i]; out[i] = x == a[i];",
    ],
)
def test_other_local_initializers_and_uses_compute_in_integers(tmp_path, suffix, body):
    source = _kernel(body)
    assert has_no_double(_translate(tmp_path, suffix, source))
    a = [-1.0, 0.0, 0.25, 4.0, 2.0, 1e300, -1e-300, 7.0]
    b = [-1.0, 1.5, 3.0, 0.1, -3.0, 1e300, -1e-300, 7.5]
    buffers = [("d", a), ("d", b), ("I", [9] * 8)]
    assert_same_values(tmp_path, source, buffers, 8, "." + suffix)


def _flags(a, b):
    x, y = struct.unpack("<dd", struct.pack("<QQ", a, b))
    results = (x < y, x <= y, x > y, x >= y, x == y, x != y)
    return sum(flag << i for i, flag in enumerate(results))


def _example():
    # Both zeros, both signs of a subnormal, infinities and two NaN encodings.
    words = (
        0,
        1,
        0x8000000000000000,
        0x8000000000000001,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF0000000000001,
        0xFFF8000000000001,
    )
    pairs = list(itertools.product(words, repeat=2))
    guard = b"\xa5" * 16
    left, right = zip(*pairs)
    buffers = {
        "a": struct.pack("<64Q", *left) + guard,
        "b": struct.pack("<64Q", *right) + guard,
        "out": b"\xcc" * 256 + guard,
    }
    expected = struct.pack("<64I", *(_flags(a, b) for a, b in pairs)) + guard
    return buffers, {**buffers, "out": expected}


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("source", [SOURCE, LOCAL_SOURCE], ids=["loads", "locals"])
def test_metal_comparisons(tmp_path, suffix, source):
    code = _translate(tmp_path, suffix, source)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
@pytest.mark.parametrize("source", [SOURCE, LOCAL_SOURCE], ids=["loads", "locals"])
def test_execute_metal_comparison_helpers_on_vulkan(tmp_path, suffix, language, source):
    path = tmp_path / ("compare." + suffix)
    path.write_text(source)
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
    assert "OpTypeInt 64 0" in assembly
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
