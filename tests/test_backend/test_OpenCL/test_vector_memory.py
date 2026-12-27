"""OpenCL C ``vloadn``, ``vstoren`` and their half-precision forms (OpenCL C 3.0 section 6.15.7).

The importer left each call as it was, and CrossGL has no function of these names, so every kernel that used one was
refused (#5473). :mod:`crosstl.backend.OpenCL.vector_memory` indexes the elements the function names.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import OpenCLToCrossGLConverter
from crosstl.backend.OpenCL.OpenCLLexer import OpenCLLexer
from crosstl.backend.OpenCL.OpenCLParser import OpenCLParser
from crosstl.backend.OpenCL.vector_memory import OpenCLVectorMemoryUnsupportedError
from crosstl.translator.lexer import Lexer as CrossGLLexer
from crosstl.translator.parser import Parser as CrossGLParser

KERNEL = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void k(
    __global float* a, __global half* h, __global uchar* b, __global int* n, __constant float* c) {{
    uint i = get_global_id(0);
{body}
}}
"""


def to_crossgl(source):
    ast = OpenCLParser(OpenCLLexer(source).tokenize()).parse()
    crossgl = OpenCLToCrossGLConverter().generate(ast)
    CrossGLParser(CrossGLLexer(crossgl).get_tokens()).parse()
    return crossgl


def kernel_lines(body):
    """The statements the importer writes for ``body``, without redundant parentheses around an index."""
    crossgl = to_crossgl(KERNEL.format(body=body))
    text = crossgl[crossgl.index("gl_GlobalInvocationID.x") :]
    return [line.strip() for line in text.splitlines()[1:] if line.strip() != "}"]


@pytest.mark.parametrize(
    "load, expected",
    [
        (
            "float4 r = vload4(i, a);",
            "var r: vec4<f32> = vec4<f32>(a[(i * 4)], a[((i * 4) + 1)], a[((i * 4) + 2)], a[((i * 4) + 3)]);",
        ),
        # Literal offsets are added up, and an offset into the buffer counts elements, not vectors.
        (
            "float3 r = vload3(2, a + 1);",
            "var r: vec3<f32> = vec3<f32>(a[7], a[8], a[9]);",
        ),
        (
            "float2 r = vload2(i, &a[5]);",
            "var r: vec2<f32> = vec2<f32>(a[((i * 2) + 5)], a[((i * 2) + 6)]);",
        ),
        (
            "uchar2 r = vload2(0, b + i);",
            "var r: vec2<u8> = vec2<u8>(b[i], b[(i + 1)]);",
        ),
        (
            "float2 r = vload2(1, (__constant float*)c);",
            "var r: vec2<f32> = vec2<f32>(c[2], c[3]);",
        ),
        ("float r = vload_half(i, h);", "var r: f32 = f32(h[i]);"),
        (
            "float3 r = vload_half3(1, h);",
            "var r: vec3<f32> = vec3<f32>(f32(h[3]), f32(h[4]), f32(h[5]));",
        ),
        # A half3 aligned to its size takes four elements.
        (
            "float3 r = vloada_half3(1, h);",
            "var r: vec3<f32> = vec3<f32>(f32(h[4]), f32(h[5]), f32(h[6]));",
        ),
    ],
)
def test_load_reads_the_elements_the_function_names(load, expected):
    assert kernel_lines(f"    {load}")[0] == expected


def test_load_has_a_vector_type_in_an_expression():
    lines = kernel_lines("    a[0] = (vload4(0, a) * 2.0f).s3;")
    assert lines == ["a[0] = (vec4<f32>(a[0], a[1], a[2], a[3]) * 2.0f).w;"]


@pytest.mark.parametrize(
    "store, expected",
    [
        (
            "float2 v = (float2)(1.0f, 2.0f); vstore2(v, i, a);",
            ["a[(i * 2)] = v.x;", "a[((i * 2) + 1)] = v.y;"],
        ),
        # The value is read once, before the first element is written.
        (
            "vstore2(vload2(1, a), 0, a + 1);",
            [
                "var cl_stored_value_0: vec2<f32> = vec2<f32>(a[2], a[3]);",
                "a[1] = cl_stored_value_0.x;",
                "a[2] = cl_stored_value_0.y;",
            ],
        ),
        # So is an index the store may overwrite.
        (
            "vstore2((int2)(7, 8), n[0], n);",
            [
                "var cl_stored_index_0: i32 = n[0];",
                "var cl_stored_value_1: vec2<i32> = vec2<i32>(7, 8);",
                "n[(cl_stored_index_0 * 2)] = cl_stored_value_1.x;",
                "n[((cl_stored_index_0 * 2) + 1)] = cl_stored_value_1.y;",
            ],
        ),
        ("vstore_half(a[i], i, h);", ["h[i] = f16(a[i]);"]),
        ("vstore_half_rtz(a[i], 3, h);", ["h[3] = cl_convert_half_rtz_f32(a[i]);"]),
        (
            "vstorea_half3(vload3(0, a), 1, h);",
            [
                "var cl_stored_value_0: vec3<f16> = f16vec3(vec3<f32>(a[0], a[1], a[2]));",
                "h[4] = cl_stored_value_0.x;",
                "h[5] = cl_stored_value_0.y;",
                "h[6] = cl_stored_value_0.z;",
            ],
        ),
    ],
)
def test_store_writes_the_elements_the_function_names(store, expected):
    assert kernel_lines(f"    {store}")[-len(expected) :] == expected


def test_vector_store_rounds_in_the_mode_the_function_names():
    lines = kernel_lines("    vstore_half2_rtp(vload2(0, a), 0, h);")
    assert "cl_convert_half_rtp_vec2_f32(vec2<f32>(a[0], a[1]))" in lines[0]


def test_address_of_a_variable_holds_one_element():
    lines = kernel_lines("    half x = (half)a[i];\n    a[i] = vload_half(i, &x);")
    assert lines[-1] == "a[i] = f32(x);"


def test_private_array_is_loaded_by_element():
    lines = kernel_lines("    float t[8];\n    float2 r = vload2(i, t + 2);")
    assert (
        lines[-1] == "var r: vec2<f32> = vec2<f32>(t[((i * 2) + 2)], t[((i * 2) + 3)]);"
    )


def test_a_cast_pointer_is_loaded_by_element():
    lines = kernel_lines("    float2 r = vload2(1, (__global float*)n);")
    assert lines[-1] == "var r: vec2<f32> = vec2<f32>(((f32*)n)[2], ((f32*)n)[3]);"


@pytest.mark.parametrize(
    "body, message",
    [
        ("float2 r = vload2(i++, a);", "side effects"),
        ("float x; float2 r = vload2(0, &x);", "address of one f32 variable"),
        ("float r = vload_half(0, a);", "takes a pointer to half"),
        (
            "for (; i < 4; vstore2((float2)(1.0f), i, a)) { ++i; }",
            "inside another expression",
        ),
    ],
)
def test_access_without_an_element_form_is_refused(body, message):
    with pytest.raises(OpenCLVectorMemoryUnsupportedError, match=message):
        to_crossgl(KERNEL.format(body=f"    {body}"))


def test_user_function_with_the_name_is_called():
    source = (
        "float2 vload2(int n, float x) { return (float2)(x); }\n"
        "__kernel void k(__global float* a) { a[0] = vload2(0, a[1]).x; }\n"
    )
    assert "vload2(0, a[1]).x" in to_crossgl(source)


BODY = """
    float4 v = vload4(i, a) + vload4(1, c);
    vstore4(v, i + 1, a);
    vstore3(vload3(0, a + 3), i, a);
    vstore2(vload2(i, n), 1, n);
    vstore_half4_rtn(v, i, h);
    vstorea_half3(vloada_half3(i, h) + vload_half3(1, h), 2, h);
    vstore_half(vload_half(i, h), 0, h);
"""


def _translate(tmp_path, backend):
    source = tmp_path / "kernel.cl"
    source.write_text(KERNEL.format(body=BODY).replace("__global uchar* b, ", ""))
    return crosstl.translate(str(source), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "backend, tool, suffix, command",
    [
        ("directx", "dxc", "hlsl", "-T cs_6_2 -E {entry} -enable-16bit-types"),
        ("opengl", "glslangValidator", "comp", "--target-env opengl -S comp"),
        ("wgsl", "naga", "wgsl", ""),
    ],
)
def test_translation_compiles(tmp_path, backend, tool, suffix, command):
    code = _translate(tmp_path, backend)
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not on PATH")
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(code)
    entry = re.search(r"void (\w+)\([^)]*SV_\w+", code)
    options = command.format(entry=entry[1] if entry else "").split()
    result = subprocess.run(
        [tool, *options, str(path)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + code
