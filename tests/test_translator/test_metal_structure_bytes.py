"""Every target reads a Metal structure at the bytes where Metal keeps its members."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
KERNEL = """#include <metal_stdlib>
using namespace metal;
{structures}
kernel void k({parameter} [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {{
{body}
}}
"""


def _read(tmp_path, target, structures, parameter, expressions, data, **options):
    """What a kernel reads from ``data``, the bytes of its first buffer."""
    body = "\n".join(
        f"    o[{index}] = float({expression});"
        for index, expression in enumerate(expressions)
    )
    source = KERNEL.format(structures=structures, parameter=parameter, body=body)
    data += bytes(-len(data) % 4 + 16)
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    _bytes, values = kernel_values(
        tmp_path,
        source,
        target,
        [("I", words), ("f", [-1.0] * len(expressions))],
        1,
        dx_layout=True,
        **options,
    )
    return values


def _source_layout(target):
    # Slang output has no option for the bytes of 8- and 16-bit values: it keeps them where it can.
    return {} if target == "slang" else {"narrow_buffer_layout": "source"}


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "slang"))
def test_vectors_of_64_bit_integers_keep_their_step(tmp_path, target):
    data = struct.pack("<f28x4q", 1, 2, 3, 4, 5) + struct.pack(
        "<f28x4q", 6, 7, -8, 9, 10
    )
    assert _read(
        tmp_path,
        target,
        "struct S { float a; long4 b; };",
        "device S* s",
        ["s[0].b.w", "s[i + 1].a", "s[1].b.x", "s[i + 1].b.y", "s[1].b.w"],
        data,
    ) == [5, 6, 7, -8, 10]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("parameter", ["device S* s", "constant S* s"])
def test_matrices_of_half_keep_their_columns(tmp_path, target, parameter):
    element = "<f4x3e2x3e2xf4x"
    data = struct.pack(element, *range(1, 9)) + struct.pack(element, *range(11, 19))
    assert _read(
        tmp_path,
        target,
        "struct S { float a; half2x3 m; float b; };",
        parameter,
        ["s[1].a", "s[1].m[0].x", "s[i + 1].m[0][2]", "s[1].m[i + 1].y", "s[1].b"],
        data,
        **_source_layout(target),
    ) == [11, 12, 14, 16, 18]


@pytest.mark.parametrize("target", TARGETS)
def test_64_bit_integers_beside_vectors_are_read_in_words(tmp_path, target):
    element = "<3f4xq8x3f4x"
    data = struct.pack(element, 1, 2, 3, 4, 5, 6, 7) + struct.pack(
        element, 8, 9, 10, -(2**33), 12, 13, 14
    )
    assert _read(
        tmp_path,
        target,
        "struct S { float3 a; long b; float3 c; };",
        "constant S* s",
        ["s[1].a.z", "s[i + 1].b", "s[1].c.x", "s[i + 1].c.z", "s[0].b"],
        data,
    ) == [10, -(2**33), 12, 14, 4]


NARROW = (
    "struct S { uchar a; half b; char c[3]; uchar3 d; short2 e; half2x2 m; float f; };"
)
NARROW_DATA = struct.pack(
    "<Bxe3bx3Bx2h4ef", 200, 0.5, -1, -2, -3, 4, 5, 250, -300, 400, 1, 2, 3, 4, 9
)


@pytest.mark.parametrize("target", TARGETS)
def test_narrow_members_of_a_constant_structure(tmp_path, target):
    expressions = ["s.a", "s.b", "s.c[i + 1]", "s.c[2]", "s.d.z", "s.e.x", "s.e.y"]
    expressions += ["s.m[0].y", "s.m[1][0]", "s.f"]
    assert _read(
        tmp_path,
        target,
        NARROW,
        "constant S& s",
        expressions,
        NARROW_DATA,
        **_source_layout(target),
    ) == [200, 0.5, -2, -3, 250, -300, 400, 2, 3, 9]


@pytest.mark.parametrize("target", TARGETS)
def test_a_constant_structure_whose_only_narrow_member_is_a_matrix(tmp_path, target):
    options = _source_layout(target) if target in ("opengl", "directx") else {}
    assert _read(
        tmp_path,
        target,
        "struct S { half2x2 m; array<float, 3> a; packed_float3 b; };",
        "constant S& s",
        ["s.m[0].y", "s.m[1][0]", "s.a[i + 2]", "s.b.x", "s.b.z"],
        struct.pack("<4e6f", *range(1, 11)),
        **options,
    ) == [2, 3, 7, 8, 10]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "matrix, form",
    [("float3x2", "<6f"), ("half4x3", "<3e2x3e2x3e2x3e"), ("half2x2", "<4e")],
)
def test_a_constant_matrix_whose_columns_are_narrow(tmp_path, target, matrix, form):
    columns, rows = int(matrix[-3]), int(matrix[-1])
    options = _source_layout(target) if target == "opengl" else {}
    count = columns * rows
    assert _read(
        tmp_path,
        target,
        "",
        f"constant {matrix}& m",
        [f"m[{index // rows}][{index % rows}]" for index in range(count)]
        + [f"m[i + 1].{'xyz'[rows - 1]}"],
        struct.pack(form, *range(1, count + 1)),
        **options,
    ) == [*range(1, count + 1), 2 * rows]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "vector, form",
    [
        ("half3", "<3e2x"),
        ("packed_ushort3", "<3H2x"),
        ("uchar3", "<3B1x"),
        ("packed_char3", "<3b1x"),
    ],
)
def test_a_constant_vector_of_three_narrow_numbers(tmp_path, target, vector, form):
    options = _source_layout(target) if target == "opengl" else {}
    value = vector.replace("packed_", "")
    assert _read(
        tmp_path,
        target,
        f"float last({value} v) {{ return v.z; }}",
        f"constant {vector}& v",
        ["v.x", "v.y", "v[i + 2]", "last(v)"],
        struct.pack(form, 5, 6, 7),
        **options,
    ) == [5, 6, 7, 7]


ALIGNED = """struct alignas(16) Lobe { packed_float2 a; };
struct S { packed_float2 a; Lobe lobe; float b; Lobe lobes[2]; };"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "vector, flags",
    [("bool2", (0, 1)), ("bool3", (1, 0, 1)), ("bool4", (0, 1, 1, 0))],
)
def test_a_constant_vector_of_flags(tmp_path, target, vector, flags):
    """The host fills one byte for each flag, and the bytes behind them can hold anything."""
    lanes = [f"s.{lane}" for lane, _flag in zip("xyzw", flags)]
    data = bytes(flags).ljust(16, b"\xff")
    parameter = f"constant {vector}& s"
    assert _read(
        tmp_path,
        target,
        "",
        parameter,
        [*lanes, "s[i + 1]"],
        data,
        **_source_layout(target),
    ) == [*flags, flags[1]]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "structures, member, element",
    [
        ("struct Part { float a; };", "Part list[1]", "list[0].a"),
        ("struct Part { float b[1]; float a; };", "Part list[1]", "list[i].a"),
        ("struct Part { float a; };", "Part list[1][1]", "list[0][i].a"),
        ("", "float2 list[1]", "list[i].y"),
        ("", "float2x2 list[1]", "list[i][1].y"),
        ("", "float list[1]", "list[i]"),
    ],
)
def test_an_array_of_one_element_in_a_constant_structure(
    tmp_path, target, structures, member, element
):
    """Metal keeps the elements less than 16 bytes apart, which WGSL allows in no uniform."""
    at = {"float list[1]": 0, "float2x2 list[1]": 3}.get(member, 1)
    at = 0 if structures == "struct Part { float a; };" else at
    values = [float(value) for value in range(1, 9)]
    assert _read(
        tmp_path,
        target,
        f"{structures} struct S {{ {member}; float4 last; }};",
        "constant S& s",
        [f"s.{element}", "s.last.z"],
        struct.pack("<8f", *values),
    ) == [values[at], 7.0]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "members, data",
    [
        ("float3 v; Part part;", (1, 2, 3, 0, 4)),
        ("float4 a; float3 v; Part part;", (9, 9, 9, 9, 1, 2, 3, 0, 4)),
        ("float3 v; Part part; float4 b;", (1, 2, 3, 0, 4, 0, 0, 0, 9)),
        ("uint2 a; uint2 b; float3 v; Part part;", (9, 9, 9, 9, 1, 2, 3, 0, 4)),
        ("float3 v; Part part; Part next[1];", (1, 2, 3, 0, 4, 5)),
    ],
)
@pytest.mark.parametrize("part", ["float n;", "Kind n;"])
def test_a_structure_behind_three_lanes_of_a_constant_structure(
    tmp_path, target, members, data, part
):
    """A ``float3`` takes 16 bytes in Metal, and WGSL places the next member at its byte 12."""
    words = [
        struct.pack("<i" if part == "Kind n;" and at == 4 + data.index(1) else "<f", n)
        for at, n in enumerate(data)
    ]
    assert _read(
        tmp_path,
        target,
        f"enum Kind {{ LOW, HIGH = 4 }}; struct Part {{ {part} }}; struct S {{ {members} }};",
        "constant S& s",
        ["s.v.x", "s.v[i + 2]", "float(s.part.n)"],
        b"".join(words) + bytes(-4 * len(words) % 16),
    ) == [1.0, 3.0, 4.0]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "parameter, value", [("constant S& s", "s"), ("constant S* s", "s[0]")]
)
def test_aligned_structures_in_structures(tmp_path, target, parameter, value):
    data = struct.pack("<2f8x2f8xf12x2f8x2f8x", *range(1, 10))
    expressions = [
        "a.y",
        "lobe.a.x",
        "lobe.a.y",
        "b",
        "lobes[0].a.x",
        "lobes[i + 1].a.y",
    ]
    assert _read(
        tmp_path,
        target,
        ALIGNED,
        parameter,
        [f"{value}.{expression}" for expression in expressions],
        data,
    ) == [2, 3, 4, 5, 6, 9]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "parameter", ["constant S* s", "device S* s", "constant S (&s)[2]"]
)
def test_packed_vectors_in_nested_arrays(tmp_path, target, parameter):
    element = "<f12f"
    data = struct.pack(element, *range(1, 14)) + struct.pack(element, *range(21, 34))
    assert _read(
        tmp_path,
        target,
        "struct S { float a; packed_float3 p[2][2]; };",
        parameter,
        [
            "s[1].a",
            "s[1].p[0][0].x",
            "s[1].p[0][1].y",
            "s[i + 1].p[1][i].z",
            "s[1].p[1][1][2]",
        ],
        data,
    ) == [21, 22, 26, 30, 33]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "parameter", ["constant S* s", "device S* s", "constant S (&s)[2]"]
)
def test_structures_of_packed_vectors_behind_a_vector(tmp_path, target, parameter):
    element = "<3f4x4f3f4x"
    data = struct.pack(element, *range(1, 11)) + struct.pack(element, *range(21, 31))
    assert _read(
        tmp_path,
        target,
        "struct Part { float a; packed_float3 b; };\nstruct S { float3 c; Part part; float3 d; };",
        parameter,
        ["s[1].c.z", "s[1].part.a", "s[i + 1].part.b.x", "s[1].part.b[2]", "s[1].d.y"],
        data,
    ) == [23, 24, 25, 27, 29]


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
def test_an_aligned_structure_that_holds_packed_vectors(tmp_path, target):
    structures = """struct Part { packed_int3 a[2]; };
struct alignas(16) S { packed_float3 a; Part part; };"""
    data = struct.pack("<3f6i12x", 1, 2, 3, *range(4, 10))
    assert _read(
        tmp_path,
        target,
        structures,
        "constant S (&s)[2]",
        ["s[1].a.z", "s[1].part.a[0].x", "s[i + 1].part.a[1].z", "s[0].part.a[1][1]"],
        data + struct.pack("<3f6i12x", 11, 12, 13, *range(14, 20)),
    ) == [13, 14, 19, 8]


@pytest.mark.parametrize("target", TARGETS)
def test_a_device_reference_to_a_structure_with_an_enumeration(tmp_path, target):
    structures = """enum Mode { Idle, Busy = 7 };
struct Part { Mode mode; float a; };
struct S { float3 a; Part part; };"""
    assert _read(
        tmp_path,
        target,
        structures,
        "device S& s",
        ["s.a.z", "int(s.part.mode)", "s.part.mode == Busy ? 1 : 2", "s.part.a"],
        struct.pack("<3f4xif8x", 1, 2, 3, 7, 5),
    ) == [3, 7, 1, 5]


@pytest.mark.parametrize("target", TARGETS)
def test_a_helper_writes_a_matrix_of_half_in_a_structure(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
struct S { uint a; half2x4 m; int b; };
void fill(device S& v, constant float* a, uint i) {
    v.m[0][1] = half(a[0]);
    v.m[i + 1].w = half(a[1]);
    v.b = 4;
}
kernel void k(device S* d [[buffer(0)]], constant float* a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    fill(d[1], a, i);
}
"""
    element = "<I4x8ei4x"
    data = struct.pack(element, *range(1, 11)) + struct.pack(element, *range(11, 21))
    written, _values = kernel_values(
        tmp_path,
        source,
        target,
        [("I", list(struct.unpack("<16I", data))), ("f", [2.5, -7.0])],
        1,
        dx_layout=True,
        **_source_layout(target),
    )
    assert struct.unpack(element, struct.pack("<16I", *written)[32:]) == (
        *(11, 12, 2.5, 14, 15, 16, 17, 18, -7.0),
        4,
    )


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
def test_packed_vectors_beside_bytes_need_no_declared_layout(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(
        KERNEL.format(
            structures="struct S { float a; packed_short2 b; uchar4 c; };",
            parameter="const device S* s",
            body="    o[i] = s[i].b.y + s[i].c.z;",
        )
    )
    assert "o[i]" in crosstl.translate(str(path), target, format_output=False)


def test_packed_vectors_in_nested_arrays_stay_packed_in_metal(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(
        KERNEL.format(
            structures="struct S { float a; packed_float3 p[2][2]; };",
            parameter="device S* s",
            body="    o[i] = s[i].p[1][i].z;",
        )
    )
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "packed_float3 p[2][2]" in code, code
