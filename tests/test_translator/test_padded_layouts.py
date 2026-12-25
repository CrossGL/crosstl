"""Buffers that MSL or std430 lay out differently, as HLSL structured buffers of padded structures.

The layouts are checked in two ways: the offsets that the HLSL rules give the padded structures against those of the
source's rules, for many generated structures, and the bytes that a translated program reads and writes when DXC
compiles it for Vulkan with HLSL's own buffer layout.
"""

from __future__ import annotations

import random
import re
import struct

import pytest

import crosstl
from crosstl.project.hlsl_record_layout import hlsl_record_layout
from crosstl.project.host_reflection import reflect_target_host_interface
from crosstl.project.storage_record_layout import (
    pack_storage_records,
    validate_storage_record_layout,
)
from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.padded_layouts import pad_structured_layouts
from crosstl.translator.semantics.structured_layouts import (
    _layout,
    _round,
    _Shapes,
)
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
LEAVES = (
    "float vec2 vec3 vec4 int ivec2 ivec3 uint uvec3 uvec4 float16 f16vec2 f16vec3 f16vec4 int16 uint16 double dvec2 "
    "dvec3 mat4 mat2"
).split()


def flat(code):
    return re.sub(r"\s+", " ", code)


def translate(tmp_path, source, suffix="metal", target="directx"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source if suffix != "metal" else HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def accepted(code):
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log


ONE = struct.unpack("<I", struct.pack("<f", 1.0))[0]


def structures(rng):
    """The text of up to three structures, each of which may hold the ones before it."""
    known, texts = [], []
    for index in range(rng.randint(1, 3)):
        members = []
        for member in range(rng.randint(1, 5)):
            type_name = rng.choice([*LEAVES, *known, *known, *known])
            extent = f"[{rng.randint(1, 3)}]" if rng.random() < 0.3 else ""
            members.append(f"{type_name} m{member}{extent};")
        known.append(f"S{index}")
        texts.append(f"struct S{index} {{ {' '.join(members)} }};")
    return "\n".join(texts), known[-1]


def value_leaves(shapes, type_node, rules, offset=0):
    """The ``(offset, size)`` of every scalar of a value that is not padding."""
    name = getattr(type_node, "name", None)
    if isinstance(type_node, A.ArrayType):
        size, alignment, _leaves = _layout(
            shapes.of(type_node.element_type, "t"), rules
        )
        for index in range(
            int(
                type_node.size.value
                if hasattr(type_node.size, "value")
                else type_node.size
            )
        ):
            start = offset + index * _round(size, alignment)
            yield from value_leaves(shapes, type_node.element_type, rules, start)
    elif name in shapes.structs:
        start = offset
        for member in shapes.structs[name].members:
            size, alignment, _leaves = _layout(
                shapes.of(member.member_type, "t"), rules
            )
            start = _round(start, alignment)
            if not member.name.startswith("padding"):
                yield from value_leaves(shapes, member.member_type, rules, start)
            start += size
    else:
        for start, size in _layout(shapes.of(type_node, "t"), rules)[2]:
            yield offset + start, size


@pytest.mark.parametrize("rules", ["metal", "std430"])
def test_padded_structures_have_the_offsets_and_stride_of_the_source(rules):
    rng = random.Random(20)
    changed = 0
    for _case in range(400):
        text, element = structures(rng)
        program = Parser(
            Lexer(
                f"shader P {{ {text} @buffer_layout({rules}) RWStructuredBuffer<{element}> items; "
                "compute { void main() { } } }"
            ).get_tokens()
        ).parse()
        source = _Shapes(program, rules)
        element_type = A.NamedType(element)
        size, alignment, _leaves = _layout(source.of(element_type, "t"), rules)
        wanted = list(value_leaves(source, element_type, rules))
        if not pad_structured_layouts(program, "directx"):
            continue
        changed += 1
        padded = _Shapes(program, "hlsl")
        storage = program.global_variables[0].var_type.generic_args[0]
        found = _layout(padded.of(storage, "t"), "hlsl")
        assert _round(found[0], found[1]) == _round(size, alignment), text
        assert list(value_leaves(padded, storage, "hlsl")) == wanted, text
    assert changed > 200


@pytest.mark.parametrize("rules", ["metal", "std430"])
def test_a_host_finds_the_source_layout_in_the_reflected_record(tmp_path, rules):
    rng = random.Random(7)
    described = 0
    for _case in range(150):
        text, element = structures(rng)
        shader = (
            f"shader P {{ {text} @buffer_layout({rules}) RWStructuredBuffer<{element}> items; "
            "compute { @numthreads(1, 1, 1) void main() { items[0] = items[1]; } } }"
        )
        program = Parser(Lexer(shader).get_tokens()).parse()
        source = _Shapes(program, rules)
        element_type = A.NamedType(element)
        size, alignment, _leaves = _layout(source.of(element_type, "t"), rules)
        wanted = list(value_leaves(source, element_type, rules))
        code = translate(tmp_path, shader, "cgl")
        held = re.search(r"RWStructuredBuffer<(\w+)> items", code).group(1)
        if held == "uint":
            continue
        layout = hlsl_record_layout(held, code)
        if layout is None:
            # Hosts pack records in 32-bit words, up to 64 fields.
            assert _round(size, alignment) % 4 or len(wanted) > 64, code
            continue
        described += 1
        assert validate_storage_record_layout(layout) == _round(size, alignment), code
        found = []
        for member in layout["structMembers"]:
            if re.search(r"(^|_)padding\d+$|^structure_gap", member["name"]):
                continue
            count = member.get("arrayLength", 1)
            stride = member["sizeBytes"] // count
            found += [
                (member["offsetBytes"] + i * stride, stride) for i in range(count)
            ]
        assert found == wanted, code
    assert described > 80


def test_a_padded_buffer_is_packed_and_described_for_the_host(tmp_path):
    source = """
struct Light { float3 color; half2 range; };
kernel void k(device Light* lights [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    lights[i].color *= 2.0f;
}
"""
    path = tmp_path / "program.hlsl"
    path.write_text(translate(tmp_path, source), encoding="utf-8")
    (resource,) = (
        resource
        for resource in reflect_target_host_interface(
            path, target="directx", stage="compute"
        )["resources"]
        if resource["name"] == "lights"
    )
    # The output declares the halves by their bits.
    halves = [0x3800, 0x4000]
    record = {"color": [1.0, 2.0, 3.0], "padding0": 0, "range": halves}
    members = {m["name"]: m for m in resource["scalarLayout"]["structMembers"]}
    record["padding1"] = [0] * members["padding1"]["arrayLength"]
    assert members["range"]["offsetBytes"] == 16
    packed = pack_storage_records(resource["scalarLayout"], [record, record])
    assert packed == [*words([1.0, 2.0, 3.0]), 0, pair(0.5, 2.0), 0, 0, 0] * 2


@pytest.mark.parametrize(
    "text",
    [
        "struct T { float a : A; };",
        "struct T { bool a; float3 b; };",
        "struct T { Missing a; };",
        "struct T { T a; };",
        "struct T { uint16_t a; };",
        "struct U { float a; }; struct T { U a[2][2]; };",
        "struct U { float a; }; struct T { U a[65]; };",
        "struct T { float a; }; struct T { float b; };",
        "struct U { float a; };",
    ],
)
def test_an_element_without_a_known_layout_is_not_described(text):
    assert hlsl_record_layout("T", text) is None


PROGRAM = """
struct Part { float mass; half charge; };
struct Inner { float3 n; half2 h; };
struct Record {
    float4 position; Part part; uint tag; Inner inner[2]; float3 points[2]; packed_float3 q; short s;
};
float total(Record r) { return r.position.x + r.inner[1].n.y + r.points[1].z + float(r.inner[0].h.y); }
void scale(thread float3& v, float by) { v *= by; }
kernel void k(device float* f [[buffer(0)]], device Record* records [[buffer(1)]], device Record* out [[buffer(2)]],
              device float3* points [[buffer(3)]], device half3* halves [[buffer(4)]],
              uint i [[thread_position_in_grid]]) {
    Record r = records[i];
    f[i] = total(records[i]) + float(records[i].part.charge) + points[i].y;
    r.inner[1].h.y = 2.0h;
    r.tag += 1;
    out[i] = r;
    out[i].inner[0] = r.inner[1];
    out[i].points[i % 2] += points[i].zyx;
    out[i].s *= 2;
    points[i] = points[i].yzx;
    points[i].y -= 1.0f;
    halves[i] = halves[i] * 2.0h;
}
"""
# The words of a Record: position 0, part 4, tag 6, inner 8 and 16 (n at 0, h at 4), points 24 and 28, q 32, s 35.
WORDS = 36


def words(values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


def number(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def pair(low, high):
    return struct.unpack("<I", struct.pack("<ee", low, high))[0]


@pytest.mark.parametrize("dx_layout", [False, True])
def test_padded_buffers_read_and_write_the_metal_bytes(tmp_path, dx_layout):
    code = translate(tmp_path, PROGRAM)
    assert "StructuredBuffer<uint>" not in code
    if not (validators.available("hlsl") and validators.command("spirv-as")):
        pytest.skip("no compiler for hlsl is installed")
    assembly = execution.as_spirv("hlsl", code, dx_layout=dx_layout)
    assert assembly, code
    (tmp_path / "program.spvasm").write_text(assembly, encoding="utf-8")
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])

    def record(index):
        item = words([float(100 * index + word) for word in range(WORDS)])
        item[5] = pair(0.5 + index, 0.0)
        item[6] = 7 + index
        item[12], item[20] = pair(1.0, 1.5 + index), pair(3.0, 4.0)
        item[35] = 11 + index
        return item

    records = [record(0), record(1)]
    points = words([float(value) for value in range(1, 9)])
    halves = [pair(1.0, 2.0), pair(3.0, 9.0), pair(4.0, 5.0), pair(6.0, 9.0)]
    f, _records, out, stored_points, stored_halves = run_compute(
        tmp_path,
        binary,
        [
            ("f", [0.0, 0.0]),
            ("I", [word for item in records for word in item]),
            ("I", [99] * 2 * WORDS),
            ("I", points),
            ("I", halves),
        ],
    )
    padding = {7, 11, 13, 14, 15, 19, 21, 22, 23, 27, 31}
    for index, item in enumerate(records):
        point = [number(word) for word in points[4 * index : 4 * index + 3]]
        assert f[index] == pytest.approx(
            number(item[0])
            + number(item[17])
            + number(item[30])
            + (1.5 + index)
            + (0.5 + index)
            + point[1]
        )
        wanted = list(item)
        wanted[6] += 1
        wanted[20] = pair(3.0, 2.0)
        wanted[8:11], wanted[12] = item[16:19], wanted[20]
        first = 24 + 4 * index
        wanted[first : first + 3] = words(
            [number(a) + b for a, b in zip(item[first : first + 3], reversed(point))]
        )
        wanted[35] = 2 * item[35]
        found = out[WORDS * index : WORDS * (index + 1)]
        # Padding inside a record is never written.
        assert {found[word] for word in padding} == {99}
        for word in set(range(WORDS)) - padding:
            mask = 0xFFFF if word in (5, 35) else 0xFFFFFFFF
            assert found[word] & mask == wanted[word] & mask, word
        rotated = [point[1], point[2] - 1.0, point[0]]
        assert stored_points[4 * index : 4 * index + 4] == [
            *words(rotated),
            points[4 * index + 3],
        ]
    assert stored_halves[0] == pair(2.0, 4.0) and stored_halves[2] == pair(8.0, 10.0)
    assert stored_halves[1] & 0xFFFF == pair(6.0, 0.0)
    assert stored_halves[1] >> 16 == halves[1] >> 16


def test_an_element_with_the_right_offsets_ends_on_its_stride(tmp_path):
    code = translate(
        tmp_path,
        "struct Pair { float2 a; float b; };\n"
        "kernel void k(device Pair* p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = p[i + 1]; }",
    )
    assert (
        "struct Pair_layout { float2 a; float b; uint padding0; }; RWStructuredBuffer<Pair_layout> p"
        in flat(code)
    )
    accepted(code)


@pytest.mark.parametrize("rules", ["metal", "std430"])
def test_direct3d_and_vulkan_rules_give_the_padded_elements_one_layout(tmp_path, rules):
    if not (validators.available("hlsl") and validators.command("spirv-as")):
        pytest.skip("no compiler for hlsl is installed")
    rng = random.Random(11)
    for _case in range(25):
        text, element = structures(rng)
        code = translate(
            tmp_path,
            f"shader P {{ {text} @buffer_layout({rules}) RWStructuredBuffer<{element}> items; "
            "compute { @numthreads(1, 1, 1) void main() { items[0] = items[1]; } } }",
            "cgl",
        )
        layouts = []
        for dx_layout in (False, True):
            assembly = execution.as_spirv("hlsl", code, dx_layout=dx_layout)
            assert assembly, code
            layouts.append(
                sorted(
                    re.findall(
                        r"OpMemberDecorate %\w+ \d+ Offset \d+|OpDecorate %\w+ ArrayStride \d+",
                        assembly,
                    )
                )
            )
        assert layouts[0] == layouts[1], code


def test_indices_and_values_are_evaluated_once_and_in_order(tmp_path):
    code = translate(
        tmp_path,
        """
        struct T { float a; float3 b; };
        T make(thread uint& n) { n += 1; T t; t.a = float(n); t.b = float3(1.0f); return t; }
        uint next(thread uint& n) { n += 1; return n; }
        kernel void k(device T* t [[buffer(0)]], device uint* order [[buffer(1)]]) {
            uint n = 0;
            t[next(n)] = make(n);
            t[order[0]] = t[1];
        }
        """,
    )
    body = flat(code[code.index("CSMain") :])
    assert body.count("next(n)") == 1 and body.count("make(n)") == 1
    assert body.index("next(n)") < body.index("make(n)")
    assert (
        "t[__cgl_index0].a = __cgl_value.a; t[__cgl_index0].b = __cgl_value.b;" in body
    )
    accepted(code)


def test_elements_are_out_arguments_and_atomics(tmp_path):
    code = translate(
        tmp_path,
        """
        shader P {
            struct T { float a; vec3 b; uint n; };
            @buffer_layout(metal) RWStructuredBuffer<T> t;
            void grow(inout vec3 v) { v *= 2.0; }
            void reset(inout T v) { v.a = 0.0; }
            compute {
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    grow(t[i].b);
                    reset(t[i]);
                    atomicAdd(t[i].n, 1u);
                }
            }
        }
        """,
        suffix="cgl",
    )
    body = flat(code[code.index("CSMain") :])
    assert "grow(t[__crossgl_integer_index].b)" in body
    assert "InterlockedAdd(t[i].n, 1" in body
    assert "reset(cgl_element_argument0);" in body
    accepted(code)


@pytest.mark.parametrize(
    "declaration", ["StructuredBuffer<vec3> many[2]", "StructuredBuffer<vec3> many[]"]
)
def test_arrays_of_buffers_have_the_std430_stride_by_default(tmp_path, declaration):
    source = f"""shader P {{
        {declaration} @binding(0); RWStructuredBuffer<vec3> one @binding(0) @group(1);
        compute {{ @numthreads(1, 1, 1) void main() {{ one[0] = many[1][2]; }} }}
    }}"""
    code = translate(tmp_path, source, "cgl")
    assert re.search(r"StructuredBuffer<vec3_stride16> many\[", code), code
    assert "one[0].value = many[1][2].value;" in code
    accepted(code)


def test_half_arrays_are_copied_by_element(tmp_path):
    source = """
struct Item { float3 a; half h[2]; half2 v[2][2]; };
kernel void k(device Item* items [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Item item = items[i];
    item.v[1][0].y += item.h[1];
    items[i + 1] = item;
}
"""
    code = translate(tmp_path, source)
    assert "StructuredBuffer<uint>" not in code
    assert re.search(r"\.v\[1\]\[0\] = asuint16\(item\.v\[1\]\[0\]\);", code), code
    accepted(code)


def test_matrix_columns_with_gaps_are_stored_as_words(tmp_path):
    code = translate(
        tmp_path,
        "kernel void k(device float3x3* m [[buffer(0)]], uint i [[thread_position_in_grid]]) "
        "{ m[i][1] = float3(1.0f); }",
    )
    assert "RWStructuredBuffer<uint> m" in code
    accepted(code)


@pytest.mark.parametrize(
    ("body", "stored"),
    [
        ("device float3* w = v + 1; w[i].x = 1.0f;", ([0] * 4 + [ONE] + [0] * 3, None)),
        ("bool3 b = bool3(true); f[i].on = b.x;", (None, [1] + [0] * 7)),
    ],
)
def test_accesses_that_no_padded_structure_has_use_words(tmp_path, body, stored):
    source = (
        "struct Flag { bool on; float3 c; };\n"
        "kernel void k(device float3* v [[buffer(0)]], device Flag* f [[buffer(1)]], "
        f"uint i [[thread_position_in_grid]]) {{ {body} }}"
    )
    # A buffer that the kernel does not name has no register in HLSL.
    unused, kept = (
        ("device Flag* f [[buffer(1)]], ", 0)
        if stored[1] is None
        else ("device float3* v [[buffer(0)]], ", 1)
    )
    source = source.replace(unused, "").replace("[[buffer(1)]]", "[[buffer(0)]]")
    values = kernel_values(
        tmp_path, source, "directx", [("I", [0] * 8)], 1, suffix=".metal"
    )
    assert list(values[0]) == stored[kept]
