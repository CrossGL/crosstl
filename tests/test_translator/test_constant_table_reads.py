"""Arrays in the ``__constant__`` memory of CUDA and HIP, read element by element at the bytes the host wrote."""

import re
import struct

import pytest

import crosstl
from crosstl.translator.semantics.array_element_buffers import (
    ArrayRowPointerUnsupportedError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

DECLARED = """
#include <cuda_fp16.h>
enum Kind { Matte, Mirror = 5, Glass };
enum class Level : unsigned char { Low, High = 9 };
struct Small { unsigned char a; short b; bool c; };
struct Wide { float3 normal; float bias; int2 cell; float scale; };
struct Row { float weights[3]; Kind kind; };
struct Frames { short id; float3 axes[2][3]; int last; };
"""
# The type, how the host packs one element, the element of number ``n``, how a kernel reads it and what it reads.
ELEMENTS = {
    "float": ("f", lambda n: [n + 0.5], "{}", lambda n: n + 0.5),
    "int": ("i", lambda n: [n - 3], "{}", lambda n: n - 3),
    "unsigned char": ("B", lambda n: [200 + n], "{}", lambda n: 200 + n),
    "signed char": ("b", lambda n: [n - 100], "{}", lambda n: n - 100),
    "short": ("h", lambda n: [n - 3000], "{}", lambda n: n - 3000),
    "bool": ("?", lambda n: [n % 3 == 1], "{}", lambda n: n % 3 == 1),
    "float2": ("2f", lambda n: [n, -n], "{}.y", lambda n: -n),
    "float3": ("3f", lambda n: [n, 2 * n, 3 * n], "{}.z", lambda n: 3 * n),
    "short3": ("3h", lambda n: [n, -n, 5 * n], "{}.z", lambda n: 5 * n),
    "uchar4": ("4B", lambda n: [n, n + 1, n + 2, n + 3], "{}.w", lambda n: n + 3),
    "Kind": ("i", lambda n: [[0, 5, 6][n % 3]], "{} == Glass", lambda n: n % 3 == 2),
    "Level": ("B", lambda n: [9 * (n & 1)], "{} == Level::High", lambda n: n & 1),
    "Small": ("Bxh?x", lambda n: [n, 7 * n, n & 1], "{}.b", lambda n: 7 * n),
    "Wide": ("4f2if4x", lambda n: [n] * 4 + [n, -n, 0.25 * n], "{}.scale", None),
    "Row": ("3fi", lambda n: [n, n + 0.25, n, 5], "{}.weights[1]", None),
    "Frames": (
        "h2x18fi",
        lambda n: [n, *(n + k for k in range(18)), 9],
        "{}.axes[1][2].y",
        None,
    ),
}
READS = {
    "Wide": lambda n: 0.25 * n,
    "Row": lambda n: n + 0.25,
    "Frames": lambda n: n + 16,
}


def _source(kind, suffix):
    read = ELEMENTS[kind][2]
    kernel = f"""
__constant__ {kind} before;
__constant__ {kind} table[24];
__constant__ {kind} grid[2][3][4];
__global__ void k(float* o) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  o[2 * i] = (float)({read.format("table[(5 * i) % 24]")});
  o[2 * i + 1] = (float)({read.format("grid[i & 1][i % 3][i & 3]")});
}}
"""
    declared = DECLARED
    if suffix == ".hip":
        declared = declared.replace("cuda_fp16.h", "hip/hip_runtime.h")
    return declared + kernel


def _bytes(kind, count):
    form, written = ELEMENTS[kind][:2]
    data = b"".join(struct.pack("<" + form, *written(n)) for n in range(count))
    return data + bytes(-len(data) % 16)


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("kind", ELEMENTS)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_element_is_read_from_the_bytes_of_the_host(tmp_path, target, kind, suffix):
    buffers = [("B", list(_bytes(kind, count))) for count in (1, 24, 24)]
    result = kernel_values(
        tmp_path,
        _source(kind, suffix),
        target,
        [*buffers, ("f", [0.0] * 48)],
        24,
        suffix,
    )
    value = ELEMENTS[kind][3] or READS[kind]
    expected = []
    for i in range(24):
        expected.append(float(value((5 * i) % 24)))
        expected.append(float(value(12 * (i & 1) + 4 * (i % 3) + (i & 3))))
    assert result[-1] == expected


ROWS = """
struct Frames { float3 axes[2][3]; int last; };
__constant__ Frames frames;
__constant__ float3 grid[2][3];
__constant__ double factor[2];
__constant__ short3 small[4];
__global__ void k(float* o) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  o[i] = frames.axes[i & 1][i % 3].y + frames.last + grid[i & 1][i % 3].z * (float)factor[i & 1] + small[i & 3].y;
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "gles"])
def test_rows_of_three_component_vectors(tmp_path, target):
    source = ROWS
    if target == "wgsl":  # which has no 64-bit floating-point numbers
        source = source.replace("double", "float")
    frames = struct.pack("<18fi", *range(18), 100)
    factor = struct.pack("<2f" if target == "wgsl" else "<2d", 2, 4)
    buffers = [
        ("B", list(data + bytes(-len(data) % 16)))
        for data in (
            frames,
            struct.pack("<18f", *range(18)),
            factor,
            struct.pack("<12h", *range(12)),
        )
    ]
    result = kernel_values(
        tmp_path, source, target, [*buffers, ("f", [0.0] * 6)], 6, ".cu"
    )
    expected = []
    for i in range(6):
        first = 3 * (3 * (i & 1) + i % 3)
        scale = 4 if i & 1 else 2
        expected.append(first + 1 + 100 + (first + 2) * scale + 3 * (i & 3) + 1)
    assert result[-1] == expected


def test_metal_and_opencl_store_packed_vectors(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(ROWS.replace("double", "float"))
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "packed_float3 axes[2][3];" in metal
    assert "packed_float3 grid[2][3];" in metal
    assert "packed_short3 elements[4];" in metal
    path.write_text(ROWS.replace("short3", "int3"))
    opencl = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "cgl_packed_float3 axes[2][3];" in opencl
    assert "cgl_packed_float3 grid[2][3];" in opencl
    if validators.available("opencl"):
        verdict = validators.validate("opencl", opencl, "compute")
        assert verdict.accepted, verdict.log


TABLE = """
__constant__ float table[4096];
__global__ void k(float* o) { int i = threadIdx.x; o[i] = table[i & 4095]; }
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", ("directx", "opengl", "gles", "slang", "vulkan"))
def test_a_kernel_reads_one_element_and_not_the_whole_table(tmp_path, target, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(TABLE)
    output = crosstl.translate(str(path), backend=target, format_output=False)
    assert "for (" not in output and "OpLoopMerge" not in output
    # The block holds words, which are spaced as any uniform buffer allows.
    if target == "vulkan":
        assert re.search(r"OpDecorate %\d+ ArrayStride 16", output)
        assert "GL_EXT_scalar_block_layout" not in output
    else:
        assert "4096" not in output and "[1024]" in output


NARROW = """
struct Pixels { uchar4 row[4]; };
__constant__ unsigned char bytes[8];
__constant__ short rows[4][8];
__constant__ uchar4 colors[8];
__constant__ Pixels pixels;
__device__ int pick(const uchar4* row, int i) { return row[i].y; }
__device__ int first(const short* row, int i) { return row[i]; }
__global__ void k(float* o) {
  int i = threadIdx.x;
  const uchar4* p = pixels.row + 1;
  const uchar4* q = &colors[2];
  o[i] = bytes[i] + rows[i & 3][i] + first(rows[i & 3], i) + p[i].y + pick(colors, i) + pick(q, i);
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_metal_keeps_the_width_of_the_elements(tmp_path, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(NARROW)
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    for member in (
        "uchar elements[8];",
        "short elements[4][8];",
        "uchar4 elements[8];",
    ):
        assert member in output
    assert "bytes_block.bytes.elements[i]" in output
    # MSL takes the address of an element in memory, not of the converted copy of one.
    assert "&uint4(" not in output
    assert "&pixels_block.pixels.row[0] + 1" in output
    assert "&colors_block.colors.elements[2]" in output


def test_a_local_variable_may_have_the_name_of_a_table(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__constant__ short t[8]; __device__ int f(int t) { return t + 1; }"
        "__global__ void k(int* o) { int i = threadIdx.x; o[i] = f(t[i]); }"
    )
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert ".elements[i]" in output and "return t + 1;" in output


def test_a_table_is_read_directly_through_crossgl(tmp_path):
    source, kernel = tmp_path / "k.cu", tmp_path / "k.cgl"
    source.write_text(TABLE)
    kernel.write_text(crosstl.translate(str(source), backend="cgl"))
    output = crosstl.translate(str(kernel), backend="directx", format_output=False)
    assert "for (" not in output and "uint4 table[1024]" in output


def _uniform(form, *values):
    data = struct.pack("<" + form, *values)
    return ("B", list(data + bytes(-len(data) % 16)))


THREAD = "int i = blockIdx.x * blockDim.x + threadIdx.x;"
STEPS = {
    "increment": "float s = table[n++]; s += table[n++]; o[i] = s + 100 * n;",
    "pointer": "o[i] = sum(&table[i], 2) + 100 * (n + 2);",
    "assignment": (
        "float s = table[i]; s += table[n = i + 1]; o[i] = s + 100 * (n + 1);"
    ),
    "call": "float s = table[next(&n)]; s += table[next(&n)]; o[i] = s + 100 * n;",
}


@pytest.mark.parametrize("element", ("float", "short"))
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_index_is_evaluated_once(tmp_path, target, step, element):
    source = f"""
__constant__ {element} table[16];
__device__ int next(int* n) {{ return (*n)++; }}
__device__ float sum(const {element}* p, int n) {{
  float s = 0;
  for (int i = 0; i < n; i++) s += *p++;
  return s;
}}
__global__ void k(float* o) {{ {THREAD} int n = i; {STEPS[step]} }}
"""
    values = [3 * n - 7 for n in range(16)]
    buffers = [_uniform("16" + element[0].replace("s", "h"), *values), ("f", [0.0] * 8)]
    result = kernel_values(tmp_path, source, target, buffers, 8, ".cu")
    assert result[-1] == [values[i] + values[i + 1] + 100 * (i + 2) for i in range(8)]


def test_nested_reads_do_not_repeat_their_index(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__constant__ int next[16]; __global__ void k(int* o) { int i = threadIdx.x; "
        "o[i] = next[next[next[next[next[next[next[next[i]]]]]]]]; }"
    )
    for target in ("directx", "opengl", "slang"):
        output = crosstl.translate(str(path), backend=target, format_output=False)
        assert len(output) < 2000


HIDDEN = {
    "variable": "float s = table[i]; { float table = 3; s += table; } o[i] = s;",
    "counter": (
        "float s = 0; for (int table = 0; table < 3; table++) s += 1; o[i] = s + table[i];"
    ),
    "array": (
        "float s = table[i]; { float table[2] = {1, 2}; s += table[i & 1] + 2 - (i & 1); } o[i] = s;"
    ),
}


@pytest.mark.parametrize("element", ("float", "unsigned char"))
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_variable_hides_a_table(tmp_path, target, hidden, element):
    source = (
        f"__constant__ {element} table[8];\n"
        f"__global__ void k(float* o) {{ {THREAD} {HIDDEN[hidden]} }}"
    )
    values = [5 * n + 1 for n in range(8)]
    table = _uniform("8f" if element == "float" else "8B", *values)
    result = kernel_values(
        tmp_path, source, target, [table, ("f", [0.0] * 8)], 8, ".cu"
    )
    assert result[-1] == [value + 3 for value in values]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_kernel_argument_hides_a_table(tmp_path, target):
    source = (
        "__constant__ float table[8];\n"
        f"__global__ void k(float* o, const float* table) {{ {THREAD} o[i] = 2 * table[i]; }}"
    )
    buffers = [_uniform("8f", *[9] * 8), ("f", [0.0] * 8), ("f", list(range(8)))]
    result = kernel_values(tmp_path, source, target, buffers, 8, ".cu")
    assert result[-2] == [2 * n for n in range(8)]


def test_another_kernel_reads_a_hidden_table(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__constant__ float table[8];\n"
        f"__global__ void a(float* o, const float* table) {{ {THREAD} o[i] = table[i]; }}\n"
        f"__global__ void b(float* o) {{ {THREAD} o[i] = table[i]; }}"
    )
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "StructuredBuffer<float> table :" in hlsl
    assert "asfloat(table_1[" in hlsl
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "constant table_1_block&" in metal


UNIONS = """
union Bits { float f; unsigned char bytes[4]; };
struct Entry { Bits bits; int n; };
__constant__ Bits plain[8];
__constant__ Entry entries[8];
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "gles"])
def test_a_table_of_unions(tmp_path, target):
    source = UNIONS + f"""__global__ void k(float* o) {{ {THREAD}
  o[i] = plain[i].f + entries[i].bits.bytes[3] + entries[i].n;
}}"""
    values = [0.5 * n for n in range(8)]
    buffers = [
        _uniform("8f", *values),
        _uniform("fi" * 8, *(v for n in range(8) for v in (values[n], 100 * n))),
        ("f", [0.0] * 8),
    ]
    result = kernel_values(tmp_path, source, target, buffers, 8, ".cu")
    high = [struct.pack("<f", value)[3] for value in values]
    assert result[-1] == [values[n] + high[n] + 100 * n for n in range(8)]


@pytest.mark.parametrize(
    "target", [t for t in VALUE_TARGETS if t not in ("gles", "wgsl")]
)
def test_a_table_beside_one_of_doubles(tmp_path, target):
    source = f"""
__constant__ unsigned char bytes[8];
__constant__ double factors[2][2];
__global__ void k(float* o) {{ {THREAD} o[i] = bytes[i] * (float)factors[i & 1][i >> 2]; }}
"""
    factors = [0.25, 1.5, -2.5, 7]
    buffers = [
        _uniform("8B", *range(200, 208)),
        _uniform("4d", *factors),
        ("f", [0.0] * 8),
    ]
    result = kernel_values(tmp_path, source, target, buffers, 8, ".cu")
    assert result[-1] == [(200 + i) * factors[2 * (i & 1) + (i >> 2)] for i in range(8)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_short_and_a_float_add_up_as_floats(tmp_path, target):
    source = f"""
struct Entry {{ short a; float b; }};
__constant__ Entry entries[8];
__global__ void k(float* o) {{ {THREAD} o[i] = entries[i].a + entries[i].b + (i > 3 ? 10 : 0); }}
"""
    table = _uniform("hxxf" * 8, *(v for n in range(8) for v in (n - 4, n + 0.25)))
    result = kernel_values(
        tmp_path, source, target, [table, ("f", [0.0] * 8)], 8, ".cu"
    )
    assert result[-1] == [2 * n - 3.75 + (10 if n > 3 else 0) for n in range(8)]


def test_metal_refuses_a_pointer_to_the_rows_of_a_narrow_table(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__constant__ short t[4][4]; __device__ int at(const short (*m)[4], int i) { return m[i][1]; }"
        "__global__ void k(int* o) { int i = threadIdx.x; o[i] = at(t, i); }"
    )
    with pytest.raises(ArrayRowPointerUnsupportedError):
        crosstl.translate(str(path), backend="metal")
