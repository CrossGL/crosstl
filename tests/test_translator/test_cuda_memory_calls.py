"""``memset``, ``memcpy`` and ``sizeof x`` in CUDA and HIP device code.

The expected values are those that C++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

ELEMENTS = """
struct S { int a; float b[2]; };
__device__ void copy(float* d, const float* s, int n) { memcpy(d, s, n * sizeof(float)); }
__global__ void k(float* o) {
  int p[8]; memset(p, 0, sizeof(p)); float q[4] = {1, 2, 3, 4}; float r[4]; memcpy(r, q, sizeof(r)); unsigned u; float f = 1.5f; memcpy(&u, &f, sizeof(u));
  o[0] = p[7] + r[3]; o[1] = u >> 23; copy(r + 1, q, 2); o[2] = r[1] + r[2] * 10; S s; memset(&s, 0, sizeof(S)); o[3] = s.a + s.b[1] + 5; S t[2]; t[1].a = 9; memcpy(&s, &t[1], sizeof(s)); o[4] = s.a;
  memcpy(o + 5, &q[1], 2 * sizeof(float)); memset(p + 2, 0xff, 4); o[7] = p[2];
}
"""
SIZES = """
__global__ void k(float* o) {
  int p[8]; memset(p, 0, sizeof p); p[1] = 3; float f = 0;
  o[0] = sizeof f + sizeof p / sizeof p[0] + sizeof *p; o[1] = p[1] + p[7] + f;
}
"""
EVERY_TARGET = ("opengl", "directx", "vulkan", "wgsl")


@pytest.mark.parametrize("target", EVERY_TARGET)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize(
    "source, expected",
    ((ELEMENTS, [4, 127, 21, 5, 9, 2, 3, -1]), (SIZES, [16, 3])),
    ids=("elements", "sizes"),
)
def test_values_are_those_of_cpp(tmp_path, source, expected, suffix, target):
    buffers = [("f", [0.0] * len(expected))]
    written = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert list(written[0]) == expected


@pytest.mark.parametrize(
    "call",
    (
        "memcpy(p, q, 6);",  # A half element.
        "memcpy(p, &x, 8);",  # Behind a variable.
        "memset(q, 1, sizeof(q));",  # No float has these bytes in every target.
        "memcpy(p, q, sizeof(q));",  # Elements of another type.
        "memcpy(p, q, n);",  # A count of bytes that may split an element.
    ),
)
def test_a_call_that_moves_no_whole_elements_is_refused(tmp_path, call):
    path = tmp_path / "kernel.cu"
    path.write_text(
        "__global__ void k(int* o, int n) { int p[4]; float q[4]; int x = 1; "
        f"{call} o[0] = p[0] + (int)q[0] + x; }}"
    )
    with pytest.raises(Exception, match="mem(set|cpy)"):
        crosstl.translate(str(path), backend="opengl", format_output=False)


BYTE_FIELD = """#include <stdint.h>
#include <string.h>
struct Record { uint16_t prefix; uint8_t bytes[4]; uint16_t tail; };
extern "C" __global__ void run(const void* raw, uint32_t* dst) {
    const Record* src = (const Record*)raw;
    uint32_t value;
    memcpy(&value, src[1].bytes, sizeof(value));
    dst[0] = value;
}
"""


@pytest.mark.parametrize("target", (*EVERY_TARGET, "slang"))
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_memcpy_reads_an_unaligned_byte_array_in_source_order(tmp_path, target, suffix):
    # A word at byte 10 straddles the second record's two words.
    words = [0, 0, 0x4567AAAA, 0xBBBB89AB]
    buffers = [("I", words), ("I", [0, 0x12345678])]
    src, dst = kernel_values(tmp_path, BYTE_FIELD, target, buffers, 1, suffix=suffix)
    assert list(src) == words
    assert list(dst) == [0x89AB4567, 0x12345678]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize(
    "source",
    [
        BYTE_FIELD.replace("uint32_t value;", "int i = 0; uint32_t value;").replace(
            "src[1]", "src[i++]"
        ),
        BYTE_FIELD.replace("bytes[4]", "bytes[3]"),
        BYTE_FIELD.replace("sizeof(value)", "3"),
    ],
    ids=("side-effect", "too-short", "partial-word"),
)
def test_memcpy_does_not_expand_unsafe_byte_reads(tmp_path, suffix, source):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    cgl = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "memcpy(" in cgl
    assert cgl.count("i++") == source.count("i++")


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_nested_copy_keeps_its_guard_and_avoids_names_in_other_functions(
    tmp_path, suffix
):
    source = """
    __device__ int bump(int cgl_element) { return cgl_element + 1; }
    __global__ void probe(int* out) {
        int src[2] = {7, 11};
        int tmp[2] = {0, 0};
        if (out[0] == 91) {
            memcpy(tmp, src, sizeof(src));
        }
        out[0] = bump(tmp[0]);
        out[1] = tmp[1];
    }
    """
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "tmp[cgl_element_] = src[cgl_element_]" in code
    for initial, expected in ((91, [8, 11]), (0, [1, 0])):
        (out,) = kernel_values(
            tmp_path, source, "vulkan", [("i", [initial, -1])], 1, suffix=suffix
        )
        assert list(out) == expected
