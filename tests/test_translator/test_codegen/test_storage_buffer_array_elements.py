import re

import pytest

import crosstl
from crosstl.translator.codegen.array_utils import (
    format_c_style_array_declaration,
    split_array_type_suffix,
)

CGL_READONLY_STORAGE_ARRAY = """@compute
@workgroup_size(1, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read> a: array<array<f32, 8>>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: u32 = gl_GlobalInvocationID.x;
    var v: array<f32, 8> = a[i];
    o[i] = v[7] + a[i][2];
}
"""

CGL_READWRITE_STORAGE_ARRAY = """@compute
@workgroup_size(1, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<array<f32, 8>>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: u32 = gl_GlobalInvocationID.x;
    var v: array<f32, 8> = a[i];
    a[i][2] = v[7];
    a[i] = v;
    o[i] = a[i][2];
}
"""

CGL_NESTED_STORAGE_ARRAY = """@compute
@workgroup_size(1, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read> a: array<array<array<f32, 4>, 2>>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: u32 = gl_GlobalInvocationID.x;
    o[i] = a[i][1][3];
}
"""

OPENCL_FLOAT8_BUFFER = """__kernel void k(__global const float8* a, __global float* o) {
    size_t i = get_global_id(0);
    o[i] = a[i].s7 + a[i].s2;
}
"""

OPENCL_FLOAT16_BUFFER = """__kernel void k(__global const float16* a, __global float* o) {
    size_t i = get_global_id(0);
    o[i] = a[i].sf + a[i].s2;
}
"""


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [
        ("StructuredBuffer<float[8]>", ("StructuredBuffer<float[8]>", "")),
        ("StructuredBuffer<float[8]>[2]", ("StructuredBuffer<float[8]>", "[2]")),
        ("array<float, 8>[2]", ("array<float, 8>", "[2]")),
        ("float[1 < 2 ? 4 : 8]", ("float", "[1 < 2 ? 4 : 8]")),
    ],
)
def test_split_array_type_suffix_ignores_generic_brackets(type_name, expected):
    assert split_array_type_suffix(type_name) == expected


@pytest.mark.parametrize(
    ("type_name", "var_name", "expected"),
    [
        ("StructuredBuffer<float[8]>", "a", "StructuredBuffer<float[8]> a"),
        ("StructuredBuffer<float[8]>[2]", "a", "StructuredBuffer<float[8]> a[2]"),
        ("float[8]", "v", "float v[8]"),
    ],
)
def test_format_c_style_array_declaration_ignores_generic_brackets(
    type_name, var_name, expected
):
    assert format_c_style_array_declaration(type_name, var_name) == expected


def _translate_text(tmp_path, filename, source, backend):
    shader_path = tmp_path / filename
    shader_path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(shader_path), backend=backend)


@pytest.mark.parametrize("backend", ["directx", "slang"])
def test_hlsl_and_slang_wrap_readonly_storage_array_elements(tmp_path, backend):
    output = _translate_text(
        tmp_path, "storage-array-elements.cgl", CGL_READONLY_STORAGE_ARRAY, backend
    )
    assert "struct CrossGLStorageArray_float_8" in output
    assert "float v[8];" in output
    assert "StructuredBuffer<CrossGLStorageArray_float_8> a" in output
    assert "StructuredBuffer<float a[8]>" not in output
    assert "StructuredBuffer<f32 a[8]>" not in output
    assert "float v[8] = a[i].v;" in output
    assert "a[i].v[2]" in output
    assert "a[i].v[2].v" not in output


@pytest.mark.parametrize("backend", ["directx", "slang"])
def test_hlsl_and_slang_wrap_readwrite_storage_array_elements(tmp_path, backend):
    output = _translate_text(
        tmp_path, "storage-array-rw.cgl", CGL_READWRITE_STORAGE_ARRAY, backend
    )
    assert "struct CrossGLStorageArray_float_8" in output
    assert "RWStructuredBuffer<CrossGLStorageArray_float_8> a" in output
    assert "RWStructuredBuffer<float> o : register(u1" in output
    assert "a[i].v[2] = v[7];" in output
    assert "a[i].v = v;" in output
    assert "o[i] = a[i].v[2];" in output


def test_metal_spells_storage_array_elements_as_metal_array(tmp_path):
    readonly_output = _translate_text(
        tmp_path, "storage-array-elements.cgl", CGL_READONLY_STORAGE_ARRAY, "metal"
    )
    assert re.search(
        r"const device array<float, 8>\s*\*\s*a \[\[buffer\(0\)\]\]", readonly_output
    )
    assert "const device float[8]*" not in readonly_output
    assert "o[i] = v[7] + a[i][2];" in readonly_output

    rw_output = _translate_text(
        tmp_path, "storage-array-rw.cgl", CGL_READWRITE_STORAGE_ARRAY, "metal"
    )
    assert re.search(r"device array<float, 8>\s*\*\s*a \[\[buffer\(0\)\]\]", rw_output)
    assert "a[i][2] = v[7];" in rw_output


@pytest.mark.parametrize(
    ("filename", "source", "count", "high", "low"),
    [
        ("opencl-float8-buffer.cl", OPENCL_FLOAT8_BUFFER, 8, "a[i].hi.w", "a[i].lo.z"),
        (
            "opencl-float16-buffer.cl",
            OPENCL_FLOAT16_BUFFER,
            16,
            "a[i].hi.hi.w",
            "a[i].lo.lo.z",
        ),
    ],
)
def test_opencl_wide_vector_buffers_translate_to_hlsl_slang_metal(
    tmp_path, filename, source, count, high, low
):
    # A wide vector is a structure of halves, which has its size and alignment.
    for backend in ("directx", "slang"):
        output = _translate_text(tmp_path, filename, source, backend)
        assert "struct cgl_float8 { float4 lo; float4 hi; };" in " ".join(
            output.split()
        )
        assert f"StructuredBuffer<cgl_float{count}> a" in output
        assert high in output and low in output

    metal_output = _translate_text(tmp_path, filename, source, "metal")
    assert re.search(
        rf"const device cgl_float{count}\s*\*\s*a \[\[buffer\(0\)\]\]", metal_output
    )
    assert high in metal_output and low in metal_output


def test_nested_storage_array_elements_translate_to_hlsl_slang_metal(tmp_path):
    for backend in ("directx", "slang"):
        output = _translate_text(
            tmp_path, "storage-array-nested.cgl", CGL_NESTED_STORAGE_ARRAY, backend
        )
        assert "struct CrossGLStorageArray_float_2_4" in output
        assert "float v[2][4];" in output
        assert "StructuredBuffer<CrossGLStorageArray_float_2_4> a" in output
        assert "a[i].v[1][3]" in output

    metal_output = _translate_text(
        tmp_path, "storage-array-nested.cgl", CGL_NESTED_STORAGE_ARRAY, "metal"
    )
    assert re.search(
        r"const device array<array<float, 4>, 2>\s*\*\s*a \[\[buffer\(0\)\]\]",
        metal_output,
    )
    assert "a[i][1][3]" in metal_output
