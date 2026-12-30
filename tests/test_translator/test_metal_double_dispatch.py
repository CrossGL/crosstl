"""Calls which must stay distinct across the Metal binary64 storage pass."""

import re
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


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_resolve_before_double_and_unsigned_share_the_word_type(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "double" not in code
    assert "words[i] = choose(x, y);" in code
    assert "return x ^ y;" in code
    assert "maximum[i] = choose_1(a, b);" in code
    assert "return cgl_binary64_fmax(" in code
    assert len(re.findall(r"^uint64_t choose(?:_1)?\(", code, re.MULTILINE)) == 2


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_avoid_names_taken_in_a_calling_kernel(tmp_path, suffix):
    source = SOURCE.replace("double a =", "double choose_1 =").replace(
        "choose(a, b)", "choose(choose_1, b)"
    )
    code = _translate(tmp_path, suffix, source)
    assert "maximum[i] = choose_2(choose_1, b);" in code
    assert "words[i] = choose(x, y);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_retain_two_exact_integer_overloads_after_removing_a_double(tmp_path, suffix):
    source = """
    __device__ unsigned choose(unsigned a, unsigned b) { return a - b; }
    __device__ unsigned char choose(unsigned char a, unsigned char b) { return a ^ b; }
    __device__ double choose(double a, double b) { return a * b; }
    extern "C" __global__ void pick(const unsigned *a, const unsigned *b, unsigned *out) {
        unsigned i = threadIdx.x;
        unsigned char x = a[i], y = b[i];
        out[i] = choose(a[i], b[i]);
        out[i + 64] = choose(x, y);
    }
    """
    code = _translate(tmp_path, suffix, source)
    assert "double" not in code
    assert "out[i] = choose(a[i], b[i]);" in code
    assert "choose_1(" in code.split("out[i + 64] =", 1)[1]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "replacement",
    [
        "choose(a + b, b)",
        "choose(a, x)",
        "choose(x, y) + a",
    ],
)
def test_a_second_signature_cannot_hide_an_unproved_call(tmp_path, suffix, replacement):
    source = SOURCE.replace("choose(a, b)", replacement)
    with pytest.raises(MetalLoweringRefused, match="double"):
        _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_non_forwarding_double_overload_is_still_rejected(tmp_path, suffix):
    source = SOURCE.replace("fmax(x, y)", "x * y")
    with pytest.raises(MetalLoweringRefused, match="double"):
        _translate(tmp_path, suffix, source)


_WITH_SINK = """
__device__ void save(double value, double *out, unsigned index) {
    out[index] = value;
}
""" + SOURCE.replace("maximum[i] = choose(a, b);", "save(choose(a, b), maximum, i);")


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_distinct_overloads_beside_a_void_buffer_helper(tmp_path, suffix):
    code = _translate(tmp_path, suffix, _WITH_SINK)
    assert "double" not in code
    assert "words[i] = choose(x, y);" in code
    assert "save(choose_1(a, b), maximum, i);" in code
    assert "return cgl_binary64_fmax(" in code
    assert "void save(uint64_t value, device uint64_t* out" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "source",
    [
        _WITH_SINK.replace("save(choose(a, b),", "save(x,"),
        _WITH_SINK.replace("out[index] = value;", "out[index] = value + 1;"),
        "__device__ void save(unsigned x, unsigned *p, unsigned i) { p[i] = x; }\n"
        + _WITH_SINK,
    ],
)
def test_still_check_void_helper_calls_bodies_and_overloads(tmp_path, suffix, source):
    with pytest.raises(MetalLoweringRefused, match="double"):
        _translate(tmp_path, suffix, source)


def _example():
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


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("source", [SOURCE, _WITH_SINK], ids=["direct", "void_helper"])
def test_mixed_overloads_on_metal(tmp_path, suffix, source):
    code = _translate(tmp_path, suffix, source)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
@pytest.mark.parametrize("source", [SOURCE, _WITH_SINK], ids=["direct", "void_helper"])
def test_mixed_overloads_on_vulkan(tmp_path, suffix, language, source):
    path = tmp_path / ("dispatch." + suffix)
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
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
