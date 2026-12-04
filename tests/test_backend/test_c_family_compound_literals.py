"""OpenCL C, CUDA and HIP import a compound literal, ``(T){...}``, as the object C initializes from its list (#3570).

The importers wrapped the brace list in a constructor call, ``Pair({3.0f, 2})``, which Metal rejects (``excess
elements in scalar initializer``), as do nvcc and hipcc, while GLSL and SPIR-V output refused it. Each case below is
one rule of C11 6.7.9: positional elements, designators, brace elision, overriding, and zero for every subobject no
element names. The expected words are what the OpenCL C source computes on a native OpenCL device, and what the
C++ rules give CUDA's and HIP's vector structures. The output buffer starts at -7, so a word the kernel does not
write shows up.
"""

import re
import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import ImportRefused
from tests.conformance.validators import validate

UNWRITTEN = -7.0
WORDS = 3

RECORDS = """
struct Pair {
    float a;
    int b;
};

struct Outer {
    struct Pair p;
    float c;
};

struct Triple {
    int a;
    int b;
    float c;
};

struct Arr {
    float v[2];
    int n;
};

typedef struct {
    float a;
    int b;
} P2;

struct PA {
    P2 ps[2];
};

float sum(struct Pair p) {
    return p.a + (float)p.b;
}
"""

# name: (kernel body, expected output words, a line of the imported CrossGL)
COMMON = {
    "positional": (
        "struct Pair u = (struct Pair){3.0f, 2}; outp[0] = u.a; outp[1] = (float)u.b;",
        [3.0, 2.0],
        "var u: Pair = Pair(3.0f, 2);",
    ),
    "short_list_zero_fills": (
        "struct Pair u = (struct Pair){4.0f}; outp[0] = u.a; outp[1] = (float)u.b;",
        [4.0, 0.0],
        "var u: Pair = Pair(4.0f, 0);",
    ),
    "designators_in_any_order": (
        "struct Pair u = (struct Pair){.b = 5, .a = 1.5f}; outp[0] = u.a; outp[1] = (float)u.b;",
        [1.5, 5.0],
        "var u: Pair = Pair(1.5f, 5);",
    ),
    "later_designator_overrides": (
        "struct Pair u = (struct Pair){.a = 1.0f, .a = 2.0f}; outp[0] = u.a; outp[1] = (float)u.b;",
        [2.0, 0.0],
        "var u: Pair = Pair(2.0f, 0);",
    ),
    "nested_braces": (
        "struct Outer o = (struct Outer){{1.0f, 2}, 3.0f};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [1.0, 2.0, 3.0],
        "var o: Outer = Outer(Pair(1.0f, 2), 3.0f);",
    ),
    "brace_elision": (
        "struct Outer o = (struct Outer){1.0f, 2, 3.0f};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [1.0, 2.0, 3.0],
        "var o: Outer = Outer(Pair(1.0f, 2), 3.0f);",
    ),
    "zero_idiom": (
        "struct Outer o = (struct Outer){0};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c + 1.0f;",
        [0.0, 0.0, 1.0],
        "var o: Outer = Outer(Pair(f32(0), 0), 0.0f);",
    ),
    "designator_path_then_member": (
        "struct Outer o = (struct Outer){.p.b = 4, .c = 1.0f};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [0.0, 4.0, 1.0],
        "var o: Outer = Outer(Pair(0.0f, 4), 1.0f);",
    ),
    "nested_designated_list": (
        "struct Outer o = (struct Outer){.c = 3.0f, .p = {.b = 2}};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [0.0, 2.0, 3.0],
        "var o: Outer = Outer(Pair(0.0f, 2), 3.0f);",
    ),
    "positional_after_designator": (
        "struct Triple t = (struct Triple){.b = 2, 3.0f};"
        " outp[0] = (float)t.a; outp[1] = (float)t.b; outp[2] = t.c;",
        [0.0, 2.0, 3.0],
        "var t: Triple = Triple(0, 2, 3.0f);",
    ),
    "structure_value_member": (
        "struct Pair q = {1.0f, 2}; struct Outer o = (struct Outer){q, 3.0f};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [1.0, 2.0, 3.0],
        "var o: Outer = Outer(q, 3.0f);",
    ),
    "nested_compound_literal": (
        "struct Outer o = (struct Outer){(struct Pair){1.0f, 2}, 3.0f};"
        " outp[0] = o.p.a; outp[1] = (float)o.p.b; outp[2] = o.c;",
        [1.0, 2.0, 3.0],
        "var o: Outer = Outer(Pair(1.0f, 2), 3.0f);",
    ),
    "array_member": (
        "struct Arr r = (struct Arr){{1.0f, 2.0f}, 3};"
        " outp[0] = r.v[0]; outp[1] = r.v[1]; outp[2] = (float)r.n;",
        [1.0, 2.0, 3.0],
        "var r: Arr = Arr({1.0f, 2.0f}, 3);",
    ),
    "array_member_elided": (
        "struct Arr r = (struct Arr){1.0f, 2.0f, 3};"
        " outp[0] = r.v[0]; outp[1] = r.v[1]; outp[2] = (float)r.n;",
        [1.0, 2.0, 3.0],
        "var r: Arr = Arr({1.0f, 2.0f}, 3);",
    ),
    "array_of_records_member": (
        "struct PA x = (struct PA){{{1.0f, 2}, {3.0f, 4}}};"
        " outp[0] = x.ps[0].a; outp[1] = (float)x.ps[0].b;"
        " outp[2] = x.ps[1].a + (float)x.ps[1].b;",
        [1.0, 2.0, 7.0],
        "var x: PA = PA({P2(1.0f, 2), P2(3.0f, 4)});",
    ),
    "typedef_name": (
        "P2 t = (P2){6.0f, 7}; outp[0] = t.a; outp[1] = (float)t.b;",
        [6.0, 7.0],
        "var t: P2 = P2(6.0f, 7);",
    ),
    "values_convert_to_member_types": (
        "int i = 3; struct Pair u = (struct Pair){i, 2.9f};"
        " outp[0] = u.a; outp[1] = (float)u.b;",
        [3.0, 2.0],
        "var u: Pair = Pair(f32(i), i32(2.9f));",
    ),
    "assignment_and_argument": (
        "struct Pair u; u = (struct Pair){8.0f, 9};"
        " outp[0] = u.a; outp[1] = sum((struct Pair){0.5f, 2});",
        [8.0, 2.5],
        "u = Pair(8.0f, 9);",
    ),
    "member_of_literal": (
        "outp[0] = ((struct Pair){2.5f, 1}).a; outp[1] = (float)((struct Pair){2.5f, 4}).b;",
        [2.5, 4.0],
        "outp[0] = Pair(2.5f, 1).a;",
    ),
}

# A CUDA or HIP vector type is a structure, so its components take part in brace elision and a short list zero-fills.
VECTOR_STRUCTURES = {
    "vector_member_elided": (
        "struct V v = (struct V){1.0f, 2.0f, 3};"
        " outp[0] = v.xy.x; outp[1] = v.xy.y; outp[2] = (float)v.n;",
        [1.0, 2.0, 3.0],
        "var v: V = V(vec2<f32>(1.0f, 2.0f), 3);",
    ),
    "vector_member_value": (
        "struct V v = (struct V){make_float2(1.0f, 2.0f), 3};"
        " outp[0] = v.xy.x; outp[1] = v.xy.y; outp[2] = (float)v.n;",
        [1.0, 2.0, 3.0],
        "var v: V = V(vec2<f32>(1.0f, 2.0f), 3);",
    ),
    "short_vector_zero_fills": (
        "float4 v = (float4){1.0f, 2.0f}; outp[0] = v.y; outp[1] = v.z; outp[2] = v.w;",
        [2.0, 0.0, 0.0],
        "var v: vec4<f32> = vec4<f32>(1.0f, 2.0f, 0.0f, 0.0f);",
    ),
}

# An OpenCL C vector is one value: a scalar initializes all of it (OpenCL C 3.0 section 6.4.5).
OPENCL_VECTORS = {
    "vector_member_value": (
        "struct V v = (struct V){(float2)(1.0f, 2.0f), 3};"
        " outp[0] = v.xy.x; outp[1] = v.xy.y; outp[2] = (float)v.n;",
        [1.0, 2.0, 3.0],
        "var v: V = V(vec2<f32>(1.0f, 2.0f), 3);",
    ),
    "scalar_fills_vector_member": (
        "struct V v = (struct V){1.0f, 3};"
        " outp[0] = v.xy.x; outp[1] = v.xy.y; outp[2] = (float)v.n;",
        [1.0, 1.0, 3.0],
        "var v: V = V(vec2<f32>(1.0f), 3);",
    ),
    "vector_literal": (
        "float2 v = (float2){1.0f, 2.0f}; outp[0] = v.x; outp[1] = v.y;",
        [1.0, 2.0],
        "var v: vec2<f32> = vec2<f32>(1.0f, 2.0f);",
    ),
}

VECTOR_RECORD = """
struct V {
    float2 xy;
    int n;
};
"""

SIGNATURES = {
    "cl": "__kernel void probe(__global float* outp)",
    "cu": "__global__ void probe(float* outp)",
    "hip": "__global__ void probe(float* outp)",
}


def _cases():
    for extension in sorted(SIGNATURES):
        extra = OPENCL_VECTORS if extension == "cl" else VECTOR_STRUCTURES
        for name, case in sorted({**COMMON, **extra}.items()):
            yield pytest.param(extension, *case, id=f"{extension}-{name}")


CASES = list(_cases())


def _source(extension, body):
    return f"{RECORDS}{VECTOR_RECORD}\n{SIGNATURES[extension]} {{\n    {body}\n}}\n"


def _translate(tmp_path, extension, body, backend):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(_source(extension, body), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _flat(code):
    return " ".join(code.split())


@pytest.mark.parametrize("extension, body, expected, crossgl", CASES)
def test_compound_literal_imports_as_the_initialized_object(
    tmp_path, extension, body, expected, crossgl
):
    assert crossgl in _flat(_translate(tmp_path, extension, body, "cgl"))


def _run_metal(source):
    metal = pytest.importorskip("Metal")
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    options = metal.MTLCompileOptions.new()
    options.setMathMode_(metal.MTLMathModeSafe)
    library, error = device.newLibraryWithSource_options_error_(source, options, None)
    assert library is not None, error
    kernel = re.search(r"kernel\s+void\s+(\w+)", source).group(1)
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_(kernel), None
    )
    assert pipeline is not None, error
    initial = struct.pack(f"{WORDS}f", *[UNWRITTEN] * WORDS)
    buffer = device.newBufferWithBytes_length_options_(initial, len(initial), 0)
    commands = device.newCommandQueue().commandBuffer()
    encoder = commands.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(buffer, 0, 0)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        metal.MTLSizeMake(1, 1, 1), metal.MTLSizeMake(1, 1, 1)
    )
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    return list(struct.unpack(f"{WORDS}f", buffer.contents().as_buffer(len(initial))))


@pytest.mark.parametrize("extension, body, expected, crossgl", CASES)
def test_compound_literal_computes_the_c_value_on_metal(
    tmp_path, extension, body, expected, crossgl
):
    source = _translate(tmp_path, extension, body, "metal")
    assert _run_metal(source) == expected + [UNWRITTEN] * (WORDS - len(expected))


VALIDATED = [
    "positional",
    "zero_idiom",
    "designator_path_then_member",
    "array_of_records_member",
]
SUFFIX = {"metal": ".metal", "hlsl": ".hlsl", "glsl": ".comp", "spirv": ".spvasm"}
BACKEND = {"metal": "metal", "hlsl": "directx", "glsl": "opengl", "spirv": "vulkan"}
HLSL_ENTRY = re.compile(r"\[numthreads\([^)]*\)\]\s*void\s+(\w+)")


@pytest.mark.parametrize("target", sorted(SUFFIX))
@pytest.mark.parametrize("name", VALIDATED)
@pytest.mark.parametrize("extension", sorted(SIGNATURES))
def test_compound_literal_output_passes_the_reference_checker(
    tmp_path, extension, name, target
):
    body = COMMON[name][0]
    code = _translate(tmp_path, extension, body, BACKEND[target])
    path = tmp_path / f"out{SUFFIX[target]}"
    path.write_text(code, encoding="utf-8")
    entry = HLSL_ENTRY.search(code).group(1) if target == "hlsl" else "main"
    results, _ = validate(path, target, tmp_path / "out.bin", entry)
    for result in results:
        assert result.status in ("accepted", "unavailable"), result.log


def test_array_compound_literal_is_an_array_constructor(tmp_path):
    body = "int k = ((int[3]){4, 5, 6})[1]; outp[0] = (float)k;"
    for extension in sorted(SIGNATURES):
        code = _translate(tmp_path, extension, body, "cgl")
        assert "var k: i32 = i32[3](4, 5, 6)[1];" in _flat(code)


REFUSED = {
    "too many values": "struct Pair u = (struct Pair){1.0f, 2, 3}; outp[0] = u.a;",
    "unknown member": "struct Pair u = (struct Pair){.z = 1.0f}; outp[0] = u.a;",
    "value of unknown kind before a structure member": (
        "struct Outer o = (struct Outer){outp[1], 2, 3.0f}; outp[0] = o.c;"
    ),
    "array designator outside the array": (
        "struct Arr r = (struct Arr){.v[2] = 1.0f}; outp[0] = r.v[0];"
    ),
}


@pytest.mark.parametrize("body", sorted(REFUSED.values()), ids=sorted(REFUSED))
@pytest.mark.parametrize("extension", sorted(SIGNATURES))
def test_compound_literal_that_cannot_be_placed_is_refused(tmp_path, extension, body):
    with pytest.raises(
        ImportRefused, match=r"compound literal \(struct (Pair|Outer|Arr)\)"
    ):
        _translate(tmp_path, extension, body, "cgl")


def test_opencl_vector_list_needs_one_value_per_component(tmp_path):
    # clang rejects a short OpenCL C vector list ("too few elements in vector initialization"); CUDA zero-fills it.
    body = "float4 v = (float4){1.0f, 2.0f}; outp[0] = v.y;"
    with pytest.raises(ImportRefused, match="one value per component"):
        _translate(tmp_path, "cl", body, "cgl")


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_omitted_member_with_a_default_initializer_is_refused(tmp_path, extension):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(
        "struct D {\n    float a;\n    int b = 4;\n};\n"
        f"{SIGNATURES[extension]} {{\n    D d = (D){{1.0f}};\n    outp[0] = (float)d.b;\n}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportRefused, match="default member initializer"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
