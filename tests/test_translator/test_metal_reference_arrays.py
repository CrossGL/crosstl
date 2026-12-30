"""A reference to an array in a buffer reads the elements where the pointer to them does."""

import pytest

import crosstl
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
OUTPUT = (
    "device float* o [[buffer(1)]], uint i [[thread_position_in_grid]])",
    "constant float3 (&p)[4] [[buffer(0)]]",
)
ELEMENTS = (
    "bool char uchar short ushort half bfloat int float ulong bool2 uchar4 half3 half4 int3 float2 float3 float4"
    " packed_float2 packed_float3 packed_half3 float2x2 float3x3"
).split()
TARGETS = ("metal", "directx", "opengl", "vulkan", "wgsl", "slang", "cuda", "hip")


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _kernel(parameter, body, before=""):
    return (
        f"{before}\nkernel void k({parameter} [[buffer(0)]], {OUTPUT[0]} {{ {body} }}\n"
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("element", ELEMENTS)
def test_a_reference_is_read_as_the_pointer_is(tmp_path, element, target):
    value = "p[(i + 1) % 4]"
    if "x" in element:
        value += "[1].x"
    elif element[-1] in "234":
        value += ".y"
    body = f"o[i] = float({value});"
    if element == "half3" and target in ("cuda", "hip"):
        with pytest.raises(StructuredLayoutUnsupportedError):
            _translate(tmp_path, _kernel(f"constant {element} (&p)[4]", body), target)
        return
    pointer = _translate(tmp_path, _kernel(f"constant {element}* p", body), target)
    for reference in (f"{element} (&p)[4]", f"array<{element}, 4>& p"):
        code = _translate(tmp_path, _kernel(f"constant {reference}", body), target)
        assert code == pointer


def _points():
    # float3 takes 16 bytes in Metal: the values are x, y, z and the padding of each element.
    return "f", [float(10 * (index // 4) + index % 4) for index in range(16)]


USES = {
    "index": ("", "o[i] = p[i].y;"),
    "function": (
        "float pick(constant float3 (&v)[4], uint i) { return v[i].y; }",
        "o[i] = pick(p, i);",
    ),
    "pointer parameter": (
        "float pick(constant float3* v, uint i) { return v[i].y; }",
        "o[i] = pick(p, i);",
    ),
    "two functions": (
        "float pick(constant float3 (&v)[4], uint i) { return v[i].y; }\n"
        "float pass(constant float3 (&v)[4], uint i) { return pick(v, i); }",
        "o[i] = pass(p, i);",
    ),
    "local reference": ("", "constant float3 (&q)[4] = p; o[i] = q[i].y;"),
    "local pointer": ("", "constant float3* q = p; o[i] = q[i].y;"),
    "element pointer": ("", "constant float3* q = p + i; o[i] = q->y;"),
    "size": (
        "",
        "o[i] = p[min(i, uint(sizeof(p) / sizeof(p[0]) - 1))].y;",
    ),
    "loop": (
        "",
        "uint n = 0; for (constant auto& v : p) { if (n++ == i) o[i] = v.y; }",
    ),
    "loop of values": (
        "",
        "uint n = 0; for (float3 v : p) { if (n++ != i) continue; o[i] = v.y; }",
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("use", USES)
def test_every_use_of_a_reference_reads_its_elements(tmp_path, use, target):
    before, body = USES[use]
    source = HEADER + _kernel(OUTPUT[1].split(" [[")[0], body, before)
    _read, written = kernel_values(
        tmp_path, source, target, [_points(), ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [1.0, 11.0, 21.0, 31.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_size_of_a_standard_array_counts_its_elements(tmp_path, target):
    source = HEADER + _kernel(
        "constant array<float3, 4>& p",
        "float s = 0; for (uint n = 0; n < p.size(); ++n) s += p[n].y; o[i] = s;",
    )
    _read, written = kernel_values(
        tmp_path, source, target, [_points(), ("f", [0.0])], 1, dx_layout=True
    )
    assert written == [64.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_copy_of_a_standard_array_has_its_elements(tmp_path, target):
    source = HEADER + _kernel(
        "constant array<float3, 4>& p", "array<float3, 4> q = p; o[i] = q[i].y;"
    )
    _read, written = kernel_values(
        tmp_path, source, target, [_points(), ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [1.0, 11.0, 21.0, 31.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "parameter",
    (
        "constant float3 (&p)[2][2]",
        "constant array<array<float3, 2>, 2>& p",
        "constant array<float3, 2>* p",
    ),
)
def test_rows_of_vectors_keep_their_distance(tmp_path, parameter, target):
    source = HEADER + _kernel(parameter, "o[i] = p[i / 2][i % 2].y;")
    _read, written = kernel_values(
        tmp_path, source, target, [_points(), ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [1.0, 11.0, 21.0, 31.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_device_reference_writes_the_elements_of_the_buffer(tmp_path, target):
    source = HEADER + _kernel(
        "device float3 (&p)[4]", "p[i].x = p[i].y * 2; o[i] = p[i].z;"
    )
    kind, before = _points()
    after, written = kernel_values(
        tmp_path, source, target, [(kind, before), ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [2.0, 12.0, 22.0, 32.0]
    assert [after[4 * index] for index in range(4)] == [2.0, 22.0, 42.0, 62.0]
    assert [after[4 * index + 1] for index in range(4)] == [1.0, 11.0, 21.0, 31.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_packed_vectors_lie_twelve_bytes_apart(tmp_path, target):
    source = HEADER + _kernel("constant packed_float3 (&p)[4]", "o[i] = p[i].y;")
    host = "f", [float(value) for value in range(12)]
    _read, written = kernel_values(
        tmp_path, source, target, [host, ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [1.0, 4.0, 7.0, 10.0]


def test_functions_for_two_extents_stay_apart(tmp_path):
    source = HEADER + _kernel(
        "constant float4 (&p)[4]",
        "o[i] = pick(p) + pick(table);",
        "constant float4 table[2] = {float4(1), float4(2)};\n"
        "float pick(constant float4 (&v)[4]) { return v[3].x; }\n"
        "float pick(constant float4 (&v)[2]) { return v[1].x; }\n",
    )
    code = _translate(tmp_path, source, "metal")
    assert code.count("[3].x") == 1 and code.count("[1].x") == 1


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_structures_in_an_array_reach_a_function(tmp_path, target):
    source = (
        "struct Light { float3 color; float power; };\n"
        "float pick(constant Light (&v)[4], uint i) { return v[i].power; }\n"
    ) + _kernel("constant Light (&p)[4]", "o[i] = pick(p, i) + p[i].color.z;")
    # The bytes of one Light are color at 0 and power at 16, and the next one starts at 32.
    lights = "f", [float(value) for value in range(32)]
    _read, written = kernel_values(
        tmp_path, HEADER + source, target, [lights, ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [6.0, 22.0, 38.0, 54.0]


def test_a_reference_to_unknown_uses_is_never_read_at_other_bytes(tmp_path):
    source = _kernel(
        "constant float3 (&p)[4]",
        "constant float* q = (constant float*)&p; o[i] = q[i];",
    )
    with pytest.raises(StructuredLayoutUnsupportedError, match="p is used other than"):
        _translate(tmp_path, source, "directx")


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_function_takes_a_reference_and_a_table(tmp_path, target):
    source = _kernel(
        "constant float3 (&p)[4]",
        "o[i] = pick(p, i) + pick(table, i);",
        "constant float3 table[4] = {float3(1), float3(2), float3(3), float3(4)};\n"
        "float pick(constant float3 (&v)[4], uint i) { return v[i].y; }\n",
    )
    # One element of p starts every 16 bytes.
    host = "f", [float(value * 10) for value in range(16)]
    _read, written = kernel_values(
        tmp_path, HEADER + source, target, [host, ("f", [0.0] * 4)], 4, dx_layout=True
    )
    assert written == [11.0, 52.0, 93.0, 134.0]
