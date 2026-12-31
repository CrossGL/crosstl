"""Metal output keeps pointer casts to records, matrices and constant storage.

A Metal program reads packed data through a cast such as ``(device const Block*)(bytes + offset)``. Metal output
declares the same record with the same members, so the cast stays as it is once the record's layout is known to be
Metal's own. The storage a cast views must also have the width the source declared: a ``uchar`` array written as
``uint`` puts three zero bytes between its elements.
"""

from __future__ import annotations

import re
import struct

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.pointer_reinterpret import (
    PointerReinterpretationError,
    metal_storage_pointer_reinterpret_contract,
    validate_pointer_reinterpretation_target,
)
from tests.metal_compiler import compile_where_available
from tests.metal_compute_dispatch import dispatch_word_buffer
from tests.metal_kernel_on_cpu import run_metal_kernel

REQUIRE_ENV = "CROSSTL_REQUIRE_REFERENCE_ALIASING_EXECUTION"

# Every record here has 16-bit alignment, so it can start at any even offset.
_KERNEL = """#include <metal_stdlib>
using namespace metal;

constant static uchar masks[4] = {1, 2, 4, 200};

struct Block { ushort d; uchar qs[6]; };
struct Shared { union { struct { ushort lo; ushort hi; }; ushort both[2]; }; uchar tail[4]; };
struct Nested { Block block; short after; };
struct Bytes { uchar b[2]; };

uint second(constant uchar* values) { return values[1]; }

kernel void views(device int* o [[buffer(0)]]) {
    device const uchar* bytes = (device const uchar*)o;
    device const Block* blocks = (device const Block*)(bytes + 2);
    o[8] = blocks->d;
    o[9] = blocks[1].qs[1];
    device const Shared* shared = (device const Shared*)(bytes + 4);
    o[10] = shared->hi + shared->both[0];
    device const Nested* nested = (device const Nested*)bytes;
    o[11] = nested->after;
    constant uchar* bits = (constant uchar*)masks;
    o[12] = bits[1] + bits[3];
    o[13] = second(masks);
    uchar local[4] = {1, 2, 3, 4};
    o[14] = ((thread Bytes*)local)[1].b[0];
    device Block* target = (device Block*)(o + 16);
    target->qs[1] = 7;
    device const float2x2* m = (device const float2x2*)(o + 18);
    o[20 + 2] = int(m[0][1].x);
}
"""

_WORDS = [0x04030201 + 0x04040404 * index for index in range(8)] + [0] * 24
_WORDS[20] = struct.unpack("<i", struct.pack("<f", 9.0))[0]


def _expected():
    data = bytearray(struct.pack("<32i", *_WORDS))

    def u16(offset):
        return struct.unpack_from("<H", data, offset)[0]

    results = {
        8: u16(2),
        9: data[2 + 8 + 2 + 1],
        10: u16(6) + u16(4),
        11: struct.unpack_from("<h", data, 8)[0],
        12: 202,
        13: 2,
        14: 3,
        16: 7 << 24,
        22: 9,
    }
    words = list(_WORDS)
    for index, value in results.items():
        words[index] = value
    return words


def _translate(tmp_path, source=_KERNEL):
    path = tmp_path / "views.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


def test_record_and_matrix_views_keep_the_cast(tmp_path):
    metal = " ".join(_translate(tmp_path).split())
    assert "reinterpret_cast<const device Block*>(bytes + 2)" in metal
    assert "reinterpret_cast<const device Shared*>(bytes + 4)" in metal
    assert "reinterpret_cast<const device Nested*>(bytes)" in metal
    assert "reinterpret_cast<device Block*>(o + 16)" in metal
    assert "reinterpret_cast<const device float2x2*>(o + 18)" in metal
    assert "struct Block { ushort d; uchar qs[6]; };" in metal


def test_viewed_narrow_storage_keeps_its_width(tmp_path):
    metal = _translate(tmp_path)
    assert "constant uchar masks[4]" in metal
    assert "uchar local[4]" in metal
    assert "reinterpret_cast<constant uchar*>(masks)" in metal


def test_narrow_storage_that_no_pointer_views_is_unchanged(tmp_path):
    metal = _translate(
        tmp_path,
        """constant uchar masks[4] = {1, 2, 4, 8};
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uchar local[4] = {1, 2, 3, 4};
    o[i] = masks[i & 3] + local[i & 3];
}""",
    )
    assert "constant uchar masks[4]" in metal
    assert "uchar local[4]" in metal


def test_views_read_and_write_the_source_bytes(tmp_path):
    metal = _translate(tmp_path)
    assert dispatch_word_buffer(metal, tmp_path, _WORDS, REQUIRE_ENV) == _expected()


def _refusal(source):
    with pytest.raises(PointerReinterpretationError) as raised:
        MetalCodeGen().generate(parse(source))
    return raised.value


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (
            "@custom_layout struct Pair { uint a; uint b; }",
            "target-lowering-unavailable",
        ),
        ("struct Pair { sampler a; uint b; }", "target-layout-unproven"),
    ],
    ids=("unknown-attribute", "sampler-member"),
)
def test_records_without_a_known_layout_are_refused(record, reason):
    error = _refusal(f"""shader main {{
    {record}
    uint read(const device uint* words) {{
        const device Pair* view = (const device Pair*)words;
        return view.b;
    }}
}}""")
    assert (error.target_type, error.reason) == ("Pair", reason)


def test_a_record_with_a_pointer_member_keeps_its_cast():
    metal = MetalCodeGen().generate(parse("""shader main {
    struct Pair { device float* a; uint b; }
    uint read(const device uint* words) {
        const device Pair* view = (const device Pair*)words;
        return view.b;
    }
}"""))
    assert re.search(r"reinterpret_cast<const device Pair ?\*>\(words\)", metal), metal


def test_views_of_narrow_registers_read_their_bytes(tmp_path):
    """A narrow parameter and a narrow vector have the bytes of the source in Metal output."""
    metal = _translate(
        tmp_path,
        """uchar high(ushort value) { return ((thread uchar*)&value)[1]; }
kernel void k(device uint* o [[buffer(0)]]) {
    uchar4 local = uchar4(o[0], o[1], o[2], o[3]);
    o[0] = ((thread ushort*)&local)[1];
    o[1] = high(ushort(o[4]));
}""",
    )
    compile_where_available(tmp_path, metal)
    [words] = run_metal_kernel(tmp_path, metal, [("I", [1, 2, 3, 4, 0x1234])])
    assert words[:2] == [0x0403, 0x12]


def test_a_converted_read_through_a_cast_without_const_reads_a_const_view(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void convert(device const float* y [[buffer(0)]],
                    device half4x4* out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  out[i] = (half4x4)(*((device float4x4*)(y + 16 * i)));
}
"""
    path = tmp_path / "convert.metal"
    path.write_text(source)

    output = crosstl.translate(str(path), backend="metal", format_output=False)

    assert "half4x4(*reinterpret_cast<const device float4x4*>(" in output


def test_a_write_through_a_cast_without_const_is_refused(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
static void store(device float4x4& value) { value = float4x4(1.0f); }
kernel void convert(device const float* y [[buffer(0)]]) {
  store(*((device float4x4*)y));
}
"""
    path = tmp_path / "store.metal"
    path.write_text(source)

    with pytest.raises(PointerReinterpretationError) as error:
        crosstl.translate(str(path), backend="metal", format_output=False)

    assert error.value.reason == "const-removal"


@pytest.mark.parametrize(("offsets", "read_only"), [(0, True), (13, True), (14, False)])
def test_nested_pointer_arithmetic_preserves_the_conversion_consumer(
    offsets, read_only
):
    view = A.PointerReinterpretNode(
        A.IdentifierNode("data"),
        A.PointerType(A.PrimitiveType("uint"), address_space="device"),
    )
    pointer = view
    for _ in range(offsets):
        pointer = A.BinaryOpNode(pointer, "+", A.IdentifierNode("offset"))
    element = A.ArrayAccessNode(pointer, A.IdentifierNode("i"))
    conversion = A.ConstructorNode(A.PrimitiveType("float"), [element])
    validate_pointer_reinterpretation_target(conversion, "metal")
    assert metal_storage_pointer_reinterpret_contract(view)["readOnlyUse"] is read_only

    # A later traversal must check the current use even for the same expression.
    validate_pointer_reinterpretation_target(
        A.AssignmentNode(element, A.IdentifierNode("value")), "metal"
    )
    assert not metal_storage_pointer_reinterpret_contract(view)["readOnlyUse"]


def test_the_first_unsupported_view_is_found_in_an_extension_field():
    class Views(list):
        def __bool__(self):
            return False

    def cast(name):
        return A.PointerReinterpretNode(
            A.IdentifierNode("data"),
            A.PointerType(A.PrimitiveType(name), address_space="device"),
        )

    program = parse("shader S {}")
    program.parent = cast("int")
    program.annotations["other"] = cast("float")
    first = cast("uint")
    program.views = {"nested": (Views([first, first]),), "next": cast("ushort")}
    program.views["cycle"] = program
    with pytest.raises(PointerReinterpretationError) as raised:
        validate_pointer_reinterpretation_target(program, "wgsl")
    assert raised.value.target_type == "uint"
    assert raised.value.reason == "target-lowering-unavailable"
