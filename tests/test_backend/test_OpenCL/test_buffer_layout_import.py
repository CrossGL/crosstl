"""OpenCL C kernel buffers keep their element layout on every target.

OpenCL C aligns each vector to its size and stores a three-component vector as four components (OpenCL C 3.0 sections
6.3.5 and 6.11.1). That is std430's layout of a buffer, except that a scalar after a ``float3`` member starts at the next
16 bytes. The importer marks such a buffer ``@buffer_layout(metal)``, as MSL's natural layout is OpenCL C's, honours
the ``packed`` and ``aligned`` attributes of a struct and its members, and refuses an element it cannot describe.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.backend.CUDA.buffer_layout_import import (
    KernelBufferLayoutError,
    RecordAttributes,
)

KERNEL = """
__kernel void k(__global T *t, __global int *o) {
    o[get_global_id(0)] = 1;
}
"""

# A float3 is stored as four floats, so b is word 4 of a and c word 8, and an element is 48 bytes long.
READ_WRITE = """
typedef struct { float3 a; float b; float3 c; } T;
__kernel void k(__global float *out, __global const T *in, __global T *back) {
    size_t i = get_global_id(0);
    out[i] = in[i].a.z + 10.0f * in[i].b + 100.0f * in[i].c.y;
    back[i].b = in[i].b + 1.0f;
    back[i].c = in[i].a;
}
"""


def _translate(tmp_path, source, backend="cgl"):
    path = tmp_path / "kernel.cl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _marker(crossgl):
    """The ``@buffer_layout`` value of the first kernel buffer of ``crossgl``, or ``None``."""
    declaration = re.search(r"@binding\(0\)(.*?)var<storage", crossgl).group(1)
    match = re.search(r"@buffer_layout\((\w+)\)", declaration)
    return match and match.group(1)


@pytest.mark.parametrize(
    ("declaration", "layout"),
    [
        ("typedef float3 T;", None),
        ("typedef struct { float a; float3 b; } T;", None),
        ("typedef struct { float3 a; float b; } T;", "metal"),
        ("typedef struct { float3 a; } S; typedef struct { S s; float b; } T;", None),
        ("typedef struct { int a; long b; } T;", None),
        ("typedef struct { float8 a; } T;", None),
        ("struct S_ { float3 a; float b; }; typedef struct S_ T;", "metal"),
        (
            "typedef struct { float4 a; float b; } __attribute__((aligned(16))) T;",
            None,
        ),
        (
            "typedef struct { float4 a; float b __attribute__((aligned(16))); } T;",
            None,
        ),
        ("typedef struct __attribute__((packed)) { int a; float b[3]; } T;", None),
        ("typedef struct __attribute__((packed)) { int a; long b; } T;", "error"),
    ],
)
def test_a_kernel_buffer_carries_the_layout_of_opencl(tmp_path, declaration, layout):
    if layout == "error":
        with pytest.raises(KernelBufferLayoutError, match="packing of its structs"):
            _translate(tmp_path, declaration + KERNEL)
        return
    assert _marker(_translate(tmp_path, declaration + KERNEL)) == layout


@pytest.mark.parametrize(
    "declaration",
    [
        "typedef struct { float a; float3 b; } __attribute__((packed)) T;",
        "typedef struct __attribute__((packed)) { float a; float3 b; } T;",
        "struct __attribute__((packed)) S_ { float a; float3 b; }; typedef struct S_ T;",
        "typedef struct { float a; float3 b __attribute__((packed)); } T;",
        "typedef struct { float4 a; } __attribute__((aligned(64))) T;",
        "typedef struct { float4 a; } __attribute__((aligned(sizeof(float8)))) T;",
        "typedef struct { float a; float b __attribute__((aligned(16))); } T;",
        "typedef struct { char a; float8 b; } __attribute__((packed)) T;",
        "typedef union { float a[3]; int b; } T;",
    ],
)
def test_an_element_without_a_crossgl_layout_is_refused(tmp_path, declaration):
    with pytest.raises(KernelBufferLayoutError, match="kernel k parameter t"):
        _translate(tmp_path, declaration + KERNEL)


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        ((), RecordAttributes()),
        (("__attribute__((packed))",), RecordAttributes(pack=1)),
        (
            ("__attribute__ (( packed, aligned(4) ))",),
            RecordAttributes(alignment=4, pack=1),
        ),
        (("__align__(16)", "alignas(8)"), RecordAttributes(alignment=16)),
        (("pragma_pack(2)", "pragma_pack(4)"), RecordAttributes(pack=2)),
        (("__attribute__((endian(host)))",), RecordAttributes()),
        (
            ("__attribute__((aligned))",),
            RecordAttributes(unmodelled="__attribute__((aligned))"),
        ),
    ],
)
def test_layout_attributes_are_read_or_reported(attributes, expected):
    assert RecordAttributes.read(attributes) == expected


def test_a_three_component_vector_has_the_size_of_four(tmp_path):
    crossgl = _translate(
        tmp_path,
        "__kernel void k(__global uint *o) {"
        " float3 v[2]; o[0] = sizeof(double3); o[1] = sizeof(v); o[2] = sizeof(short3); }",
    )
    assert re.findall(r"o\[\d\] = (\d+)", crossgl) == ["32", "32", "8"]


def test_the_size_of_a_structure_is_the_one_of_its_c_layout(tmp_path):
    # The numbers are those of clang with its vector types.
    crossgl = _translate(
        tmp_path,
        "typedef struct { float3 p; uchar c; } A;"
        "typedef struct { A a[2]; float8 w; ulong n; char t; } B;"
        "__kernel void k(__global uint *o) {"
        " B b; o[0] = sizeof(A); o[1] = sizeof(B); o[2] = sizeof(b.a); o[3] = offsetof(B, n); }",
    )
    assert re.findall(r"o\[\d\] = (\d+)", crossgl) == ["32", "128", "64", "96"]


@pytest.mark.parametrize("target", ["glsl", "slang", "wgsl", "spirv"])
def test_struct_members_are_read_and_written_where_the_host_stores_them(
    tmp_path, target
):
    from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
    from tools.coverage import execution, validators

    code = _translate(tmp_path, READ_WRITE, target)
    tools = all(validators.command(tool) for tool in ("spirv-as", "spirv-dis"))
    if not (validators.available(target) and tools):
        pytest.skip(f"no {target} compiler")
    assembly = tmp_path / "out.spvasm"
    assembly.write_text(execution.as_spirv(target, code), encoding="utf-8")
    binary = tmp_path / "out.spv"
    run_tool(["spirv-as", "--target-env", "spv1.3", str(assembly), "-o", str(binary)])
    words = [float(value) for value in range(24)]
    out, _inputs, back = run_compute(
        tmp_path, binary, [("f", [0.0] * 2), ("f", words), ("f", [-1.0] * 24)]
    )
    assert out == [2.0 + 40.0 + 900.0, 14.0 + 160.0 + 2100.0]
    assert [back[4], back[8:11]] == [5.0, [0.0, 1.0, 2.0]]
    assert [back[16], back[20:23]] == [17.0, [12.0, 13.0, 14.0]]
