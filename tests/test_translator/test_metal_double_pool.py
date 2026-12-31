"""CUDA and HIP binary64 pooling through a local accumulator on Metal."""

import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate
from .test_metal_double_minmax import OVERLOADS, _choose

SOURCE = OVERLOADS + """
extern "C" __global__ void pool(const double* src, double* out) {
    unsigned i = threadIdx.x;
    double hi = 0;
    double lo = 0;
    bool seen = false;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned p = i * 4 + j + 1;
        if (seen) {
            hi = upper(hi, src[p]);
            lo = fmin(src[p], lo);
        } else {
            hi = src[p];
            lo = src[p];
            seen = true;
        }
    }
    out[1 + i] = hi;
    out[65 + i] = lo;
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_each_extremum_reads_its_own_word(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    for name in ("hi", "lo"):
        assert "uint64_t " + name + " = " in code
    assert "hi = upper(hi, src[p]);" in code
    assert "lo = cgl_binary64_fmin(src[p], lo);" in code
    assert "double" not in code and "float(" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "original,replacement",
    [
        ("double hi = 0;", "double hi = src[1];"),
        ("double hi = 0;", "double hi = 1;"),
        ("double hi = 0;", "double hi = -0.0;"),
        ("upper(hi, src[p])", "upper(lo, src[p])"),
        ("hi = upper(hi, src[p]);", "hi = src[p];"),
        ("hi = upper(hi, src[p]);", "hi += src[p];"),
        ("hi = src[p];", "hi = lo;"),
        ("hi = src[p];", "double* ptr = &hi; ptr[0] = src[p];"),
        ("hi = src[p];", "{ double hi = src[1]; hi = src[p]; }"),
        ("hi = src[p];", "out[1 + i] = (hi = src[p]);"),
    ],
)
def test_other_initializers_aliases_and_writes_compute_in_integers(
    tmp_path, suffix, original, replacement
):
    source = SOURCE.replace(original, replacement)
    assert has_no_double(_translate(tmp_path, suffix, source))
    items = [0.5, -1.0, 1e300, -2.5e-310, 3.0, 7.25, -8.0, 4.0, 1.0]
    buffers = [("d", items), ("d", [9.0] * 67)]
    assert_same_values(tmp_path, source, buffers, 2, "." + suffix)


def _example():
    sign = 1 << 63
    nan = 0x7FF8000000000067
    snan = 0xFFF0000000000034
    one = 0x3FF0000000000000
    inf = 0x7FF0000000000000
    groups = [
        (sign + one, sign + inf, sign + 1, sign + one + 1),
        (nan, snan, nan, snan),
        (sign, 0, sign, 0),
        (0, sign, 0, sign),
        (one + 1, one, one - 1, one),
        (nan, 1, sign + 1, snan),
        (sign + inf, inf, nan, 0),
        (1, 2, 3, 4),
    ] * 8
    maxima, minima = [], []
    for group in groups:
        high = low = group[0]
        for word in group[1:]:
            high = _choose(high, word, True)
            low = _choose(word, low, False)
        maxima.append(high)
        minima.append(low)
    guard = bytes.fromhex("a9d5d1014e78c761")
    src = b"".join(struct.pack("<4Q", *group) for group in groups)
    buffers = {"src": guard + src + guard, "out": guard + b"\x52" * 1024 + guard}
    expected = guard + struct.pack("<128Q", *(maxima + minima)) + guard
    return buffers, dict(buffers, out=expected)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_pool_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_pool_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("pool." + suffix)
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
