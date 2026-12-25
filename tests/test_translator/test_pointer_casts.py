"""Memory read and written as another type through a C pointer cast, from CUDA and HIP source."""

import shutil

import pytest

import crosstl
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering, validators

HIP_INCLUDE = "#include <hip/hip_runtime.h>\n"

LOCALS = """
struct Pair { float a; int b; };
struct Mixed { unsigned char tag; short s; float v[2]; float2 w; };
__device__ float flip(float x) { *(unsigned int*)&x ^= 0x80000000u; return x; }
extern "C" __global__ void k(float* outp, const float* raw) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i != 0) return;
    float f = raw[1];
    int bits = *(int*)&f;
    outp[0] = (float)(bits >> 20);
    outp[1] = flip(f);
    float3 v = make_float3(1.5f, 2.5f, 3.5f);
    outp[2] = ((float*)&v)[1] + ((float*)&v)[raw[0] > 5.0f ? 0 : 2];
    float2 r = make_float2(4.25f, 0.0f);
    *(int*)&r.y = 77;
    Pair p = *(Pair*)&r;
    outp[3] = p.a + p.b;
    unsigned char* bytes = (unsigned char*)&f;
    outp[4] = bytes[0] + 2 * bytes[1] + 3 * bytes[2] + 4 * bytes[3];
    bytes[3] = 0x40;
    bytes[2] = 0x20;
    outp[5] = f;
    float a[4];
    for (int j = 0; j < 4; j++) a[j] = j + 0.5f;
    float2 h = *(float2*)&a[2];
    outp[6] = h.x * 10 + h.y;
    ((float2*)a)[1] = make_float2(9.0f, 8.0f);
    outp[7] = a[2] * 10 + a[3];
    Mixed m;
    m.tag = 3;
    m.s = -5;
    m.v[0] = 1;
    m.v[1] = 2;
    m.w = make_float2(6, 7);
    int tag = ((unsigned char*)&m)[0], s = ((short*)&m)[1];
    outp[8] = tag + s + ((float*)&m)[2] + ((float*)&m)[5];
    int4 q = make_int4(1, 2, 3, 4);
    Pair* pp = (Pair*)&q;
    pp->a = 2.0f;
    (pp + 1)->b += 10;
    outp[9] = (q.x >> 28) + q.y + q.z + q.w;
    long long big = 0x0000000500000007LL;
    int2 lohi = *(int2*)&big;
    outp[10] = lohi.x + 100 * lohi.y;
    *(int*)&big = 9;
    outp[11] = (float)(big >> 32) + (float)(big & 0xff);
    float2 z = reinterpret_cast<const float2&>(p);
    outp[12] = z.x;
    reinterpret_cast<int&>(f) = 1073741824;
    outp[13] = f;
}
"""
# What the program above writes when g++ compiles it with -fno-strict-aliasing.
LOCAL_INPUT = [9.0, -3.7, 2.0, 3.0]
LOCAL_VALUES = [-1018, 3.7, 4, 81.25, 1705, 2.5125, 28.5, 98, 7, 23, 507, 14, 4.25, 2]

BUFFERS = """
struct Pair { float a; float b; };
__device__ float second(const float* p, int i) { return ((const Pair*)p)[i].b; }
extern "C" __global__ void k(float* outp, float* raw) {
    int* p = (int*)raw;
    Pair t = *(Pair*)raw;
    const Pair* z = reinterpret_cast<const Pair*>(raw + 2);
    outp[0] = t.b + z[0].a + ((unsigned char*)raw)[3] + second(raw, 1);
    p[2] = 7;
    ((Pair*)raw)->a = 2.0f;
    Pair* moved = (Pair*)raw;
    moved++;
    outp[1] = moved->b + p[2];
}
"""

BUFFER_INPUT = [1.5, 2.5, 3.5, 4.5]
BUFFER_VALUES = [73.5, 11.5]

DOUBLE = """
extern "C" __global__ void k(double* outp, const double* raw) {
    double d = raw[0];
    int2 words = *(int2*)&d;
    words.y ^= 0x80000000;
    *(int2*)&d = words;
    outp[0] = d;
}
"""

TARGETS = ["glsl", "hlsl", "spirv", "wgsl", "slang", "cuda", "hip", "opencl", "rust"]


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(source, target="cgl"):
        path = tmp_path / f"kernel.{request.param}"
        path.write_text((HIP_INCLUDE if request.param == "hip" else "") + source)
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


def check(target, code):
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


def test_a_cast_to_a_pointer_is_spelled_as_one(translate):
    code = translate(BUFFERS)
    assert "((i32*)raw)" in code
    assert "((Pair*)(raw + 2))" in code
    assert "ptr<Pair>(" not in code


def test_a_cast_to_a_reference_names_the_object(translate):
    assert "(*((vec2<f32>*)(&p)))" in translate(LOCALS)


@pytest.mark.parametrize("target", TARGETS)
def test_buffers_and_locals_are_read_as_other_types(translate, target):
    if target != "hlsl":
        check(target, translate(BUFFERS, target))
    if target != "wgsl":  # It has no 64-bit integers.
        check(target, translate(LOCALS, target))


@pytest.mark.parametrize("target", ["glsl", "hlsl", "spirv", "slang", "cuda", "hip"])
def test_the_words_of_a_double(translate, target):
    check(target, translate(DOUBLE, target))


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_c_output_casts_the_pointer(translate, target):
    code = translate(BUFFERS, target)
    assert "int* p = ((int*)(raw));" in code
    assert "Pair t = *((Pair*)(raw));" in code


def test_a_whole_scalar_is_a_bit_cast(translate):
    code = translate(LOCALS, "glsl")
    assert "int bits = floatBitsToInt(f);" in code


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "spirv"])
def test_an_access_outside_the_variable_is_refused(translate, target):
    source = """
extern "C" __global__ void k(float* outp) {
    float f = 1.0f;
    int2 r = *(int2*)&f;
    outp[0] = r.y;
}
"""
    with pytest.raises(Exception) as refused:
        translate(source, target)
    assert getattr(refused.value, "code", None) or getattr(
        refused.value, "project_diagnostic_code", None
    )


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "spirv"])
@pytest.mark.parametrize(
    "source, given, expected",
    [(LOCALS, LOCAL_INPUT, LOCAL_VALUES), (BUFFERS, BUFFER_INPUT, BUFFER_VALUES)],
    ids=["locals", "buffers"],
)
def test_the_values_are_those_of_c(
    translate, tmp_path, target, source, given, expected
):
    if source is BUFFERS and target == "hlsl":
        pytest.skip("HLSL output has no structure views of a buffer of scalars")
    lowers = target == "spirv" or lowering.can_lower(target)
    if not shutil.which("spirv-as") or not lowers:
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = execution.as_spirv(target, translate(source, target))
    outp, _raw = _run(
        tmp_path, env, assembly, [("f", [0.0] * len(expected)), ("f", given)]
    )
    assert outp == pytest.approx(expected, rel=1e-5)


# OpenCL C output does not take the entry parameters of Metal yet.
METAL_TARGETS = [target for target in TARGETS if target != "opencl"]
METAL_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


@pytest.mark.parametrize("target", METAL_TARGETS)
@pytest.mark.parametrize(
    "source_type, member, statement",
    [
        ("uint8_t", "uint8_t bits[1];", "value = *(thread View*)(&source);"),
        ("uint16_t", "uint8_t bits;", "value = *(thread View*)(&source);"),
        ("uint8_t", "uint8_t bits;", "*(thread View*)(&source) = value;"),
    ],
    ids=["array-member", "part-of-the-scalar", "write"],
)
def test_a_metal_scalar_is_viewed_as_a_structure(
    tmp_path, target, source_type, member, statement
):
    path = tmp_path / "view.metal"
    path.write_text(f"""{METAL_HEADER}
struct View {{ {member} }};
kernel void view(device uint* output [[buffer(0)]]) {{
    {source_type} source = 1;
    View value;
    {statement}
    output[0] = uint(source);
}}
""")
    check(target, crosstl.translate(str(path), backend=target, format_output=False))


@pytest.mark.parametrize("target", METAL_TARGETS)
def test_a_metal_buffer_is_viewed_as_bytes(tmp_path, target):
    path = tmp_path / "bytes.metal"
    path.write_text(f"""{METAL_HEADER}
kernel void read_byte(const device uint32_t* words [[buffer(0)]],
                      device uint* out_values [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {{
    const device uint8_t* bytes = (const device uint8_t*)words;
    out_values[gid] = bytes[gid];
}}
""")
    check(target, crosstl.translate(str(path), backend=target, format_output=False))


@pytest.mark.parametrize("target", ["glsl", "slang", "spirv", "wgsl", "rust"])
def test_an_opencl_helper_takes_a_buffer_of_another_type(tmp_path, target):
    path = tmp_path / "helper.cl"
    path.write_text("""
void f(__global int* p) { *p = 1; }
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void k(__global float* a) { f((__global int*)a); }
""")
    check(target, crosstl.translate(str(path), backend=target, format_output=False))


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "spirv"])
def test_a_pointer_with_one_unwritten_access_keeps_its_declaration(translate, target):
    source = """
extern "C" __global__ void k(float* outp) {
    float2 v[2];
    v[0] = make_float2(1.0f, 2.0f);
    v[1] = make_float2(3.0f, 4.0f);
    float* values = (float*)v;
    values[1] = 5.0f;
    for (int i = 0; i < 4; i++) { outp[i] = values[i]; }
}
"""
    try:
        code = translate(source, target)
    except Exception as refused:
        assert getattr(refused, "project_diagnostic_code", None) or getattr(
            refused, "code", None
        )
    else:
        check(target, code)


DECLARED_FIRST = """
#include <metal_stdlib>
using namespace metal;
template <typename T> T half_of(T x);
template <> inline float half_of<float>(float x) { return x * 0.5f; }
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float2 v = float2(1.0, 2.0);
    thread float* p = (thread float*)&v;
    o[i] = half_of<float>(p[1]);
}
"""


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_a_function_declared_without_a_body_has_no_casts(tmp_path, target):
    path = tmp_path / "probe.metal"
    path.write_text(DECLARED_FIRST)
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    assert "0.5" in generated
