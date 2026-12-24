"""Storage blocks in Rust and Mojo output are structured buffers (``crosstl/translator/semantics/block_buffers.py``).

The generators bind a GLSL block of one runtime array. Rust output refused any other block, and Mojo output wrote it as
a local of the kernel, so its stores reached no buffer. A std430 block that is one runtime array is now a buffer of its
elements, and one without a runtime array a buffer of one element.
"""

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from crosstl.translator.refusals import MojoRefusal
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler
from tools.coverage import execution, lowering, validators

GLSL = """#version 450
layout(local_size_x = 1) in;
struct Cell { vec4 a; vec4 b; };
layout(std430, binding = 0) buffer A { vec3 v[]; } a;
layout(std430, binding = 1) readonly buffer B { Cell c[]; } b;
layout(std430, binding = 2) buffer D { vec4 lo; vec4 hi; int n; int m[3]; } d;
void main() {
    uint i = gl_GlobalInvocationID.x;
    a.v[i] = b.c[i].a.xyz * 2.0;
    a.v[i].y = 1.0;
    d.hi = d.lo + b.c[i + 1u].b;
    d.m[1] = d.n;
}
"""

# The same buffers as the SPIR-V importer writes them.
SPIRV_FORM = """shader main {
    struct Cell { vec4 a; vec4 b; };
    struct A { vec3 v[]; };
    RWStructuredBuffer<A> a @set(0) @binding(0);
    struct B { Cell c[]; };
    StructuredBuffer<B> b @set(0) @binding(1);
    struct D { vec4 lo; vec4 hi; int n; int m[3]; };
    RWStructuredBuffer<D> d @set(0) @binding(2);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            a[0].v[i] = b[0].c[i].a.xyz * 2.0;
            a[0].v[i].y = 1.0;
            d[0].hi = d[0].lo + b[0].c[i + 1u].b;
            d[0].m[1] = d[0].n;
        }
    }
}
"""

BLOCK = """#version 450
layout(local_size_x = 1) in;
%s
layout(std430, binding = 1) buffer Out { float outp[]; } o;
void main() { o.outp[0] = %s; }
"""


def _translate(tmp_path, source, target, name="probe.comp"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "source, name", [(GLSL, "probe.comp"), (SPIRV_FORM, "probe.cgl")]
)
def test_rust_binds_a_storage_block_as_a_slice(tmp_path, source, name):
    code = _translate(tmp_path, source, "rust", name)
    assert "a: &mut [Vec4]" in code and "b: &[Cell]" in code
    assert "d: &mut [D]" in code
    assert "d[0].hi = " in code and "d[0].m[1] = d[0].n;" in code
    if not lowering.can_lower("rust"):
        pytest.skip("rust-gpu is not installed")
    assembly = execution.as_spirv("rust", code)
    for binding in range(3):
        assert f"Binding {binding}" in assembly
    assert "ArrayStride 16" in assembly


@pytest.mark.parametrize(
    "source, name", [(GLSL, "probe.comp"), (SPIRV_FORM, "probe.cgl")]
)
def test_a_mojo_kernel_receives_a_storage_block_as_a_pointer(tmp_path, source, name):
    code = _translate(tmp_path, source, "mojo", name)
    assert "a: UnsafePointer[SIMD[DType.float32, 4], MutAnyOrigin]" in code
    assert "b: UnsafePointer[Cell, MutAnyOrigin]" in code
    assert "d: UnsafePointer[D, MutAnyOrigin]" in code
    assert "d[0].hi = " in code
    if find_mojo_compiler() is None:
        pytest.skip("Mojo is not installed")
    verdict = validators.validate("mojo", code, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["rust", "mojo"])
def test_two_blocks_may_have_one_type(tmp_path, target):
    source = """shader main {
    struct Block { vec4 v[]; };
    RWStructuredBuffer<Block> a @set(0) @binding(0);
    RWStructuredBuffer<Block> b @set(0) @binding(1);
    compute {
        void main() { a[0].v[1] = b[0].v[2]; }
    }
}
"""
    code = _translate(tmp_path, source, target, "probe.cgl")
    assert "a[1] = b[2]" in code.replace("[Int(1)]", "[1]")


@pytest.mark.parametrize("target", ["rust", "mojo"])
def test_a_runtime_arrays_length_is_the_buffers(tmp_path, target):
    source = BLOCK % (
        "layout(std430, binding = 0) buffer In { vec4 v[]; } i;",
        "float(i.v.length())",
    )
    code = _translate(tmp_path, source, target)
    assert ("i.len()" if target == "rust" else "i_length") in code


@pytest.mark.parametrize(
    "target, error", [("rust", RustLoweringRefused), ("mojo", MojoRefusal)]
)
@pytest.mark.parametrize(
    "block, value",
    [
        ("layout(std430, binding = 0) buffer In { uint n; float v[]; } i;", "i.v[2]"),
        ("layout(std140, binding = 0) buffer In { float v[4]; } i;", "i.v[2]"),
        ("layout(std140, binding = 0) buffer In { float v[]; } i;", "i.v[2]"),
        ("layout(std430, binding = 0) buffer In { vec4 v; } i[2];", "i[1].v.x"),
    ],
    ids=["header", "std140", "std140-runtime-array", "array"],
)
def test_other_storage_blocks_are_refused(tmp_path, block, value, target, error):
    with pytest.raises(error):
        _translate(tmp_path, BLOCK % (block, value), target)


def test_a_block_whose_elements_mojo_places_elsewhere_is_refused(tmp_path):
    # std430 puts w at byte 12; Mojo's SIMD member holds 16 bytes.
    source = BLOCK % (
        "struct P { vec3 p; float w; };\nlayout(std430, binding = 0) buffer In { P v[]; } i;",
        "i.v[1].w",
    )
    with pytest.raises(MojoRefusal, match="places its elements or members at other"):
        _translate(tmp_path, source, "mojo")


@pytest.mark.parametrize(
    "matrix, element",
    [
        ("mat4", "CrossGLMatrixF32C4R4"),
        ("mat3", "CrossGLMatrixF32C3R3"),
        ("mat2", "CrossGLMatrixF32C2R2"),
    ],
)
def test_mojo_reads_the_matrices_of_a_block(tmp_path, matrix, element):
    source = BLOCK % (
        f"layout(std430, binding = 0) buffer In {{ {matrix} v[]; }} i;",
        "i.v[1][1].y",
    )
    code = _translate(tmp_path, source, "mojo")
    assert f"i: UnsafePointer[{element}, MutAnyOrigin]" in code
    assert "i[1].c1[1]" in code
    if find_mojo_compiler() is None:
        pytest.skip("Mojo is not installed")
    verdict = validators.validate("mojo", code, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["rust", "mojo"])
def test_a_helper_receives_a_block_named_with_an_underscore(tmp_path, target):
    # glslang names a block without an instance name '_', which is a pattern in Rust and Mojo.
    source = SPIRV_FORM.replace(
        "    compute {",
        "    float first(uint i) { return _[0].v[i].x; }\n    compute {",
    )
    source = source.replace("RWStructuredBuffer<A> a ", "RWStructuredBuffer<A> _ ")
    source = source.replace("a[0].v[i] = ", "_[0].v[i] = first(i) * ")
    source = source.replace("a[0].v[i].y", "_[0].v[i].y")
    code = _translate(tmp_path, source, target, "probe.cgl")
    assert "first(i, __)" in code
