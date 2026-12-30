"""A byte-addressed Metal load or store must evaluate the original buffer subscript once."""

import struct

import pytest

import crosstl
from crosstl.translator.refusals import MetalRefusal
from tests.kernel_value_helpers import kernel_values

from .test_bit_functions import _run_metal

SOURCE = """#version 450
layout(local_size_x=1) in;
layout(std430, binding=0) readonly buffer Input { uvec3 src[]; };
layout(std430, binding=1) buffer Output { uvec4 dst[]; };
void main() {
    uint i = 0u;
    uvec3 value = src[0].x > 4u ? src[i++] : src[2];
    dst[0] = uvec4(value, i);
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "load.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


def test_post_increment_stays_in_the_selected_arm(tmp_path):
    metal = _translate(tmp_path, SOURCE)
    assert metal.count("i++") == 1
    selected = metal.split(" ? ", 1)[1].split(" : ", 1)[0]
    assert "input + ((i++) * 16)" in selected


def test_plain_element_index_needs_no_helper(tmp_path):
    metal = _translate(tmp_path, SOURCE.replace("i++", "i"))
    assert "__crossgl_load_glsl_buffer" not in metal
    assert "input + (i * 16 + 8)" in metal


def test_distinct_accesses_evaluate_an_inout_call_once_each(tmp_path):
    source = SOURCE.replace(
        "void main()", "uint nextIndex(inout uint i) { return i++; }\nvoid main()"
    ).replace(
        "src[0].x > 4u ? src[i++] : src[2];",
        "src[nextIndex(i)];\n    value += src[nextIndex(i)];",
    )
    metal = _translate(tmp_path, source)
    assert metal.count("nextIndex(i)") == 2
    assert metal.count("static uint3 __crossgl_load_glsl_buffer") == 1


def test_an_atomic_reservation_is_shared_by_all_lanes(tmp_path):
    source = SOURCE.replace("uvec4 dst[]", "uint count; uvec4 dst[]").replace(
        "src[i++]", "src[atomicAdd(count, 1u)]"
    )
    metal = _translate(tmp_path, source)
    assert metal.count("atomic_fetch_add_explicit(") == 1
    assert "atomic_fetch_add_explicit(" in metal.split(" ? ", 1)[1].split(" : ", 1)[0]


@pytest.mark.parametrize("qualifier", ["volatile", "coherent"])
def test_scalar_loads_keep_buffer_qualifiers(tmp_path, qualifier):
    source = SOURCE.replace("readonly", f"{qualifier} readonly")
    metal = _translate(tmp_path, source)
    assert f"{qualifier} const device uchar* buffer" in metal
    assert f"reinterpret_cast<{qualifier} const device uint*>(buffer" in metal
    assert metal.count("i++") == 1


@pytest.mark.parametrize(
    "element,statement",
    [
        ("Item", "Item item = src[i++]; uvec3 value = item.v;"),
        ("Item", "uvec3 value = src[i++].v;"),
        ("mat3", "mat3 m = src[i++]; uvec3 value = uvec3(m[1]);"),
    ],
)
def test_member_and_aggregate_loads_take_one_address(tmp_path, element, statement):
    source = SOURCE.replace(
        "layout(local_size", "struct Item { uvec3 v; uint other; };\nlayout(local_size"
    ).replace("uvec3 src", f"{element} src")
    source = source.replace(
        "uvec3 value = src[0].x > 4u ? src[i++] : src[2];", statement
    )
    assert _translate(tmp_path, source).count("i++") == 1


@pytest.mark.parametrize("first,expected", [(5, (5, 6, 7, 1)), (1, (11, 12, 13, 0))])
def test_conditional_buffer_index_on_the_metal_gpu(tmp_path, first, expected):
    metal = _translate(tmp_path, SOURCE)
    # std430 arrays of uvec3 have four words per element. The last result is the final index.
    words = struct.pack("<12I", first, 6, 7, 0, 8, 9, 10, 0, 11, 12, 13, 0)
    assert _run_metal(metal, (words,), 4, "I") == expected


def _write(statement):
    return f"""#version 450
layout(local_size_x=1) in;
layout(std430, binding=0) readonly buffer Input {{ uvec3 src[]; }};
layout(std430, binding=1) buffer Output {{ uvec4 dst[]; }};
void main() {{
    uint i = 0u;
    dst[0] = uvec4(1u, 2u, 3u, 4u);
    {statement}
    dst[1] = uvec4(i);
}}
"""


def _written(tmp_path, metal):
    """The words of ``dst`` when the Metal text is read again and run."""
    buffers = [("I", [5, 6, 7, 0]), ("I", [0] * 12)]
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    return kernel_values(tmp_path, metal, "vulkan", buffers, 1, **options)[1]


@pytest.mark.parametrize(
    "statement, first",
    [
        ("dst[i++] = uvec4(src[0], 12u);", [5, 6, 7, 12]),
        ("dst[i++] += uvec4(src[0], 12u);", [6, 8, 10, 16]),
        ("dst[i++].yz = src[0].xy;", [1, 5, 6, 4]),
        ("dst[i++].zy += src[0].xy;", [1, 8, 8, 4]),
    ],
)
def test_expanded_stores_evaluate_their_index_once(tmp_path, statement, first):
    metal = _translate(tmp_path, _write(statement))
    assert metal.count("i++") == 1
    assert _written(tmp_path, metal) == [*first, 1, 1, 1, 1, 0, 0, 0, 0]


def test_ordinary_stores_keep_direct_byte_offsets(tmp_path):
    metal = _translate(tmp_path, _write("dst[i] += uvec4(src[0], 12u);"))
    assert "__crossgl_buffer_offset" not in metal
    assert "output + (i * 16 + 12)" in metal


def test_scalar_update_can_still_be_used_as_a_value(tmp_path):
    source = _write("dst[2].x = (dst[i++].z += src[0].x);")
    metal = _translate(tmp_path, source)
    assert metal.count("i++") == 1
    assert _written(tmp_path, metal) == [1, 2, 8, 4, 1, 1, 1, 1, 8, 0, 0, 0]


def test_expanded_store_cannot_be_embedded_in_an_expression(tmp_path):
    source = _write("dst[2] = (dst[i++] = uvec4(src[0], 12u));")
    with pytest.raises(
        MetalRefusal, match="assignment cannot be used as an expression"
    ):
        _translate(tmp_path, source)


def test_compound_store_address_on_the_metal_gpu(tmp_path):
    metal = _translate(tmp_path, _write("dst[i++] += uvec4(src[0], 12u);"))
    words = struct.pack("<4I", 5, 6, 7, 0)
    assert _run_metal(metal, (words,), 8, "I") == (6, 8, 10, 16, 1, 1, 1, 1)
