"""Local arrays that a function reads as another type, as ggml's CUDA kernels read the scales of a block.

See :mod:`crosstl.translator.semantics.private_view_copies`.
"""

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import (
    DirectXPrivatePointerParameterError,
)
from crosstl.translator.codegen.opengl_values import OpenGLPrivatePointerParameterError
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from tests.kernel_value_helpers import kernel_values

HELPERS = """
#include <cstdint>
__device__ float dot(const int* v, const uint8_t* sc, const uint8_t* m) {
    float sum = 0;
    for (int i = 0; i < 2; ++i) { sum += v[i] * sc[i] - m[i]; }
    return sum;
}
__device__ int last(const uint8_t* bytes) { const uint8_t* end = bytes + 3; return *end; }
__device__ int through(const uint8_t* bytes) { return last(bytes) + bytes[0]; }
__device__ void clear(uint8_t* bytes) { bytes[1] = 0; }
__global__ void k(float* o, const uint32_t* x) { int i = blockIdx.x; int v[2]; v[0] = 1; v[1] = 10; """
REFUSALS = (
    DirectXPrivatePointerParameterError,
    OpenGLPrivatePointerParameterError,
    PointerReinterpretationError,
)
# ``x`` holds the bytes 0 to 7, and four groups run.
CASES = {
    "pointers beside one another": (
        "uint32_t aux[2]; aux[0] = x[0]; aux[1] = x[1]; "
        "const uint8_t* sc = (const uint8_t*) aux; const uint8_t* m = sc + 4; o[i] = dot(v, sc + i, m);",
        # sc[i] + 10 * sc[i + 1] - 4 - 5
        [1.0, 12.0, 23.0, 34.0],
    ),
    "argument": (
        "uint16_t aux[2]; aux[0] = x[0] & 0xffff; aux[1] = x[1] >> 16; o[i] = through((const uint8_t*) aux);",
        [7.0] * 4,
    ),
    "moving pointer": (
        "uint32_t aux[1]; aux[0] = x[1]; const uint8_t* p = (const uint8_t*) aux; p += i; o[i] = *p;",
        [4.0, 5.0, 6.0, 7.0],
    ),
    "each pass of a loop": (
        "uint32_t aux[1]; o[i] = 0; for (int n = 0; n < 2; n++) { aux[0] = x[n] + i; "
        "const uint8_t* p = (const uint8_t*) aux; o[i] += through(p); }",
        # 3 + 0 + 7 + 4, and the lowest byte of both words is higher by i
        [14.0, 16.0, 18.0, 20.0],
    ),
    "write through a saved pointer before the copy": (
        "uint32_t aux[1]; uint32_t* saved = &aux[0]; *saved = x[1]; "
        "const uint8_t* sc = (const uint8_t*) aux; o[i] = through(sc);",
        [11.0] * 4,
    ),
    "64-bit integers": (
        "uint32_t aux[4]; for (int n = 0; n < 4; n++) { aux[n] = x[n == 2]; } "
        "const uint64_t* p = (const uint64_t*) aux; p++; o[i] = (uint8_t)(p[0] >> (16 * i));",
        [4.0, 6.0, 0.0, 2.0],
    ),
    "words of bytes": (
        "uint8_t bytes[8]; for (int n = 0; n < 8; n++) { bytes[n] = n * i; } "
        "const uint16_t* p = (const uint16_t*) bytes; p++; o[i] = p[i & 1];",
        [0.0, 5.0 * 256 + 4, 6.0 * 256 + 4, 15.0 * 256 + 12],
    ),
}


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "slang", "rust", "vulkan", "wgsl"]
)
@pytest.mark.parametrize("name", CASES)
def test_values(tmp_path, name, target):
    body, expected = CASES[name]
    buffers = [("f", [0.0] * 4), ("I", [0x03020100, 0x07060504])]
    source = HELPERS + body + " }"
    values = kernel_values(tmp_path, source, target, buffers, 4, suffix=".cu")
    assert values[0] == expected


@pytest.mark.parametrize(
    "body",
    [
        "uint32_t aux[1]; aux[0] = x[0]; clear((uint8_t*) aux); o[i] = aux[0];",
        "uint32_t aux[1]; aux[0] = x[0]; const uint8_t* p = (const uint8_t*) aux; aux[0] = 7; o[i] = last(p);",
    ],
    ids=["written through the view", "written beside the view"],
)
def test_a_view_that_shares_a_write_is_no_copy(tmp_path, body):
    path = tmp_path / "kernel.cu"
    path.write_text(HELPERS + body + " }")
    try:
        code = crosstl.translate(str(path), backend="opengl", format_output=False)
    except ValueError:
        return
    assert "aux_view" not in code


def _saved_address(before, after):
    helpers = """
    __device__ void put(uint32_t& a, uint32_t v) { a = v; }
    __device__ void change(uint32_t* a, uint32_t v) { a[0] = v; }
    """
    source = HELPERS.replace("__global__", helpers + "__global__")
    return source + f"""
        uint32_t aux[1]; aux[0] = x[0];
        {before}
        const uint8_t* sc = (const uint8_t*) aux;
        {after}
        o[i] = through(sc);
    }}
    """


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    "before, after",
    [
        ("uint32_t* saved = aux;", "saved[0] = x[1];"),
        ("auto saved = aux;", "saved[0] = x[1];"),
        ("uint32_t* saved = &aux[0];", "*saved = x[1];"),
        ("uint32_t* saved; saved = aux;", "*saved = x[1];"),
        ("uint32_t* a = aux; uint32_t* saved = a + 0;", "saved[0] = x[1];"),
        ("uint32_t* saved = aux;", "change(saved, x[1]);"),
        ("", "put(aux[0], x[1]);"),
    ],
)
def test_a_saved_address_can_change_the_view(tmp_path, before, after, target):
    source = _saved_address(before, after)
    buffers = [("f", [0.0] * 4), ("I", [0x03020100, 0x07060504])]
    values = kernel_values(tmp_path, source, target, buffers, 4, suffix=".cu")
    # A snapshot of the array would give 3, the sum before the write.
    assert values[0] == [11.0] * 4


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_two_views_of_which_one_writes_are_refused(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(
        _saved_address("uint8_t* saved = (uint8_t*) aux;", "saved[0] = 18;")
    )
    with pytest.raises(REFUSALS):
        crosstl.translate(str(path), backend=target, format_output=False)
