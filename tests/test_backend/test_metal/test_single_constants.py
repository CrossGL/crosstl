"""A constant that is one vector or matrix is read from the bytes that a Metal host writes.

``constant half3& tint`` takes three halves in eight bytes and ``constant float2x2& turn`` has its columns eight bytes
apart (MSL 3.2 tables 2.3 to 2.5). A uniform block gives every half 32 bits, or places every column 16 bytes apart.
"""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

# A scalar's format in a buffer and its bytes.
SCALARS = {
    "float": ("f", 4),
    "half": ("e", 2),
    "short": ("h", 2),
    "uchar": ("B", 1),
    "bool": ("?", 1),
}
TARGETS = ["vulkan", "directx", "opengl", "slang", "wgsl"]
OPTIONS = {"source_options": {"threadgroup_size": (1, 1, 1)}}


def _layout(scalar, rows, columns, packed=False):
    """The byte offsets of the components of a Metal vector or matrix, and its size."""
    size = SCALARS[scalar][1]
    column = size * (rows if packed or rows != 3 else 4)
    offsets = [
        index * column + row * size for index in range(columns) for row in range(rows)
    ]
    return offsets, column * columns


def _host_words(scalar, offsets, size):
    """The 32-bit words a Metal host writes, and the values in them."""
    form, _bytes = SCALARS[scalar]
    data, values = bytearray(-(-size // 16) * 16), []
    for index, offset in enumerate(offsets):
        value = index % 3 == 1 if scalar == "bool" else 3 * index + 1
        struct.pack_into(f"<{form}", data, offset, value)
        values.append(float(value))
    return list(struct.unpack(f"<{len(data) // 4}I", bytes(data))), values


def _kernel(declaration, parameter, reads):
    stores = "\n".join(f"    o[{i}] = float({read});" for i, read in enumerate(reads))
    return f"""
#include <metal_stdlib>
using namespace metal;
{declaration}
kernel void f({parameter} [[buffer(0)]], device float* o [[buffer(1)]]) {{
{stores}
}}
"""


def _read(tmp_path, target, source, words, count):
    buffers = [("I", words), ("f", [0.0] * count)]
    return list(kernel_values(tmp_path, source, target, buffers, 1, **OPTIONS)[1])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "scalar, columns, rows",
    [
        ("float", 2, 2),
        ("float", 3, 2),
        ("float", 4, 3),
        ("half", 2, 2),
        ("half", 3, 3),
        ("half", 2, 4),
    ],
)
def test_matrix_constants_keep_their_columns(tmp_path, target, scalar, columns, rows):
    if target == "opengl" and scalar == "half":
        pytest.skip("OpenGL output gives a half 32 bits")
    offsets, size = _layout(scalar, rows, columns)
    words, values = _host_words(scalar, offsets, size)
    reads = [f"m[{c}][{r}]" for c in range(columns) for r in range(rows)]
    source = _kernel("", f"constant {scalar}{columns}x{rows}& m", reads)
    assert _read(tmp_path, target, source, words, len(reads)) == values


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang", "wgsl"])
@pytest.mark.parametrize("held", ["reference", "structure"])
@pytest.mark.parametrize(
    "type_name, scalar, lanes",
    [
        ("half3", "half", 3),
        ("packed_half3", "half", 3),
        ("short3", "short", 3),
        ("uchar3", "uchar", 3),
        ("uchar4", "uchar", 4),
        ("bool2", "bool", 2),
        ("bool4", "bool", 4),
    ],
)
def test_narrow_vector_constants_are_read_from_their_bytes(
    tmp_path, target, held, type_name, scalar, lanes
):
    offsets, size = _layout(scalar, lanes, 1, type_name.startswith("packed"))
    words, values = _host_words(scalar, offsets, size)
    if held == "structure":
        declaration = f"struct Args {{ {type_name} v; }};"
        parameter, value = "constant Args& args", "args.v"
    else:
        declaration, parameter, value = "", f"constant {type_name}& v", "v"
    reads = [f"{value}[{lane}]" for lane in range(lanes)]
    source = _kernel(declaration, parameter, reads)
    assert _read(tmp_path, target, source, words, lanes) == values


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang", "wgsl"])
def test_half_matrices_in_a_constant_structure(tmp_path, target):
    offsets, size = _layout("half", 3, 3)
    offsets = [*range(0, 8, 2), *(8 + offset for offset in offsets), 32]
    words, values = _host_words("half", offsets, 34)
    reads = [f"args.turn[{c}][{r}]" for c in range(2) for r in range(2)]
    reads += [f"args.colors[{c}][{r}]" for c in range(3) for r in range(3)]
    source = _kernel(
        "struct Args { half2x2 turn; half3x3 colors; half gain; };",
        "constant Args& args",
        [*reads, "args.gain"],
    )
    assert _read(tmp_path, target, source, words, len(values)) == values


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize("held", ["element", "member"])
def test_buffers_of_half_matrices_with_three_rows(tmp_path, target, held):
    """HLSL packs the columns six bytes apart, and Metal places them eight bytes apart."""
    offsets, size = _layout("half", 3, 2)
    declaration, element, place = "", "half2x3", "b[1]"
    start = size
    if held == "member":
        declaration = "struct Item { half gain; half2x3 m; };"
        element, place, start = "Item", "b[0].m", 8
    words, values = _host_words("half", [start + o for o in offsets], start + size)
    source = f"""
#include <metal_stdlib>
using namespace metal;
{declaration}
kernel void f(device {element}* b [[buffer(0)]], device float* o [[buffer(1)]]) {{
    for (int c = 0; c < 2; ++c)
        for (int r = 0; r < 3; ++r)
            o[c * 3 + r] = {place}[c][r];
    {place}[1] = half3(0.5h, 1.5h, 2.5h);
    {place}[0].y = 7.0h;
}}
"""
    buffers = [("I", words), ("f", [0.0] * 6)]
    memory, read = kernel_values(tmp_path, source, target, buffers, 1, **OPTIONS)
    assert list(read) == values
    stored = struct.pack(f"<{len(words)}I", *memory)
    after = [struct.unpack_from("<e", stored, start + offset)[0] for offset in offsets]
    assert after == [values[0], 7.0, values[2], 0.5, 1.5, 2.5]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_reads_metals_columns_of_three_rows(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(_kernel("", "constant float3x3& m", ["m[1][0]"]))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "const float3x3& m" not in code
    assert "* 12u) + 4u" in code


@pytest.mark.parametrize("target", TARGETS)
def test_a_project_reads_metals_columns_too(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(_kernel("", "constant float2x2& m", ["m[1][0]"]))
    options = {"keep_target_constant_layouts": True}
    words, _values = _host_words("float", *_layout("float", 2, 2))
    options = {"source_options": {**OPTIONS["source_options"], **options}}
    buffers = [("I", words), ("f", [0.0])]
    result = kernel_values(tmp_path, path.read_text(), target, buffers, 1, **options)
    assert list(result[1]) == [7.0]
