"""Entry-point parameters that are resources, in the rust-gpu output (:mod:`.codegen.rust_gpu_entry_resources`).

CUDA, HIP, OpenCL C and Metal entry points take their textures, images, samplers and buffers as parameters, and a file
often has several of them. Rust output refused the textures and images, every resource of a Metal vertex or fragment
function, and two kernels that number different resources alike.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tools.coverage import validators

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"


def _rust(tmp_path, name, source, stages=("compute",)):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    if validators.available("rust"):
        for stage in stages:
            verdict = validators.validate("rust", code, stage)
            assert verdict.accepted, verdict.log
    return code


def _bindings(code, entry):
    """``{name: binding}`` of the resources entry point ``entry`` binds."""
    signature = re.search(rf"pub fn {entry}\((.*)\) -> \(\)", code)[1]
    found = re.findall(r"binding = (\d+)\)\] (\w+):", signature)
    return {name: int(binding) for binding, name in found}


def test_metal_kernel_textures_take_the_slots_after_its_buffers(tmp_path):
    code = _rust(
        tmp_path,
        "shader.metal",
        METAL + """
float4 twice(texture2d<float, access::read_write> t, uint2 p) { return t.read(p) * 2.0; }
kernel void probe(texture2d<float> src [[texture(0)]],
                  texture2d<float, access::read_write> img [[texture(1)]],
                  texture2d<uint, access::write> cnt [[texture(2)]],
                  sampler s [[sampler(0)]],
                  device float* o [[buffer(0)]],
                  uint2 p [[thread_position_in_grid]]) {
    img.write(twice(img, p) + src.sample(s, float2(0.5), level(0.0)), p);
    cnt.write(uint4(p.x, 2, 3, 4), p);
    o[0] = float(img.get_width());
}
""",
    )
    # As in the SPIR-V output: buffers, textures, then samplers, each at its index or the next free slot.
    assert _bindings(code, "probe") == {"o": 0, "src": 1, "img": 2, "cnt": 3, "s": 4}
    assert "img: &Image!(2D, type=f32, sampled=false)" in code
    assert "cnt: &Image!(2D, type=u32, sampled=false)" in code


@pytest.mark.parametrize("extension, dialect", [("cu", "cuda"), ("hip", "hip")])
def test_kernel_texture_and_surface_objects_are_bound(tmp_path, extension, dialect):
    code = _rust(
        tmp_path,
        f"probe.{extension}",
        """
extern "C" __global__ void probe(float* outp, cudaTextureObject_t tex, cudaSurfaceObject_t img, float k) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    outp[i] = tex2D<float>(tex, 0.5f, 0.25f) * k;
    surf2Dwrite(make_float4(1.0f, 2.0f, 3.0f, outp[i]), img, (int)i * 16, 0);
}
""".replace("cuda", dialect),
    )
    assert "tex: &Image!(2D, type=f32, sampled)" in code
    assert "img: &Image!(2D, format=rgba32f, sampled=false)" in code
    slots = _bindings(code, "probe")
    assert slots["outp"] == 0
    assert {"img", "tex", "tex_sampler"} < set(slots)
    assert len(set(slots.values())) == len(slots) == 5


def test_arrays_of_textures_and_images_are_bound(tmp_path):
    code = _rust(
        tmp_path,
        "shader.metal",
        METAL + """
kernel void probe(array<texture2d<float>, 4> tex [[texture(0)]],
                  array<texture2d<float, access::write>, 2> img [[texture(4)]],
                  sampler s [[sampler(0)]], device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = tex[2].sample(s, float2(0.5), level(0.0)).x;
    img[1].write(float4(1.0), uint2(i, 0));
}
""",
    )
    assert "tex: &[Image!(2D, type=f32, sampled); 4]" in code
    assert "img: &[Image!(2D, type=f32, sampled=false); 2]" in code
    assert _bindings(code, "probe") == {"o": 0, "tex": 1, "img": 4, "s": 2}


def test_a_surface_of_one_component_reads_and_writes_scalars(tmp_path):
    code = _rust(
        tmp_path,
        "probe.cu",
        """
extern "C" __global__ void probe(float* outp, cudaSurfaceObject_t img) {
    int i = threadIdx.x;
    outp[i] = surf2Dread<float>(img, i * 4, 0);
    surf2Dwrite(outp[i] * 2.0f, img, i * 4, 1);
}
""",
    )
    assert "img: &Image!(2D, format=r32f, sampled=false)" in code
    assert "img.write(IVec2::new(i, 1), (outp[i as usize] * 2.0))" in code


def test_typed_uavs_of_hlsl_have_no_format(tmp_path):
    code = _rust(
        tmp_path,
        "shader.hlsl",
        """
RWTexture2D<float4> img : register(u0);
RWTexture3D<uint> counts : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { img[id.xy] = img[id.xy] * 2.0; counts[id] = counts[id] + 1u; }
""",
    )
    assert "img: &Image!(2D, type=f32, sampled=false)" in code
    assert "counts: &Image!(3D, type=u32, sampled=false)" in code


def test_metal_vertex_and_fragment_functions_share_one_set_of_slots(tmp_path):
    code = _rust(
        tmp_path,
        "shader.metal",
        METAL + """
struct U { float4x4 mvp; float4 tint; };
struct F { float4 scale; };
struct VOut { float4 pos [[position]]; float2 uv; };
vertex VOut vmain(const device float4* verts [[buffer(0)]], constant U& u [[buffer(1)]],
                  uint id [[vertex_id]]) {
    VOut o;
    o.pos = u.mvp * verts[id];
    o.uv = verts[id].xy;
    return o;
}
fragment float4 fmain(VOut in [[stage_in]], constant F& f [[buffer(0)]], constant U& u [[buffer(1)]],
                      texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
    return tex.sample(s, in.uv) * u.tint * f.scale;
}
""",
        stages=("vertex", "fragment"),
    )
    assert _bindings(code, "vmain") == {"verts": 0, "u": 1}
    # Both functions declare u alike, so it is one block; f cannot take slot 0 of the pipeline from verts.
    assert _bindings(code, "fmain") == {"f": 2, "u": 1, "tex": 3, "s": 4}


KERNELS = [
    pytest.param(
        "kernels.metal",
        METAL + """
kernel void k1(device float* a [[buffer(0)]], texture2d<float> t [[texture(0)]],
               uint i [[thread_position_in_grid]]) { a[i] = t.read(uint2(0)).x; }
kernel void k2(device uint* b [[buffer(0)]], device float* a [[buffer(1)]], texture2d<uint> t [[texture(0)]],
               uint i [[thread_position_in_grid]]) { b[i] = t.read(uint2(0)).x; a[i] = 1.0; }
kernel void k3(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 2.0; }
""",
        [{"a": 0, "t": 1}, {"b": 0, "k2_a": 1, "k2_t": 2}, {"a": 0}],
        id="metal",
    ),
    pytest.param(
        "kernels.cl",
        """
__kernel void k1(__global float* a) { a[get_global_id(0)] = 1.0f; }
__kernel void k2(__global uint* b, __global float* a) {
    size_t i = get_global_id(0);
    { float a = 2.0f; b[i] = (uint)a; }
    a[i] = 3.0f;
}
__kernel void k3(__global float* a) { a[get_global_id(0)] = 2.0f; }
""",
        [{"a": 0}, {"b": 0, "k2_a": 1}, {"a": 0}],
        id="opencl",
    ),
    pytest.param(
        "values.cl",
        """
float half_of(float x) { float a = x * 0.5f; return a; }
__kernel void k1(__global float* a, int n) { a[0] = half_of((float)n); }
__kernel void k2(__global float* a, float n) { a[0] = n; }
__kernel void k3(__global uint* out, __global float* a, int n) { out[n] = (uint)a[n]; }
""",
        [
            {"a": 0, "k1_args": 1},
            {"a": 0, "k2_args": 1},
            {"out": 0, "k3_a": 1, "k3_args": 2},
        ],
        id="opencl-values",
    ),
    pytest.param(
        "values.cu",
        """
__global__ void k1(float* a, int n) { a[threadIdx.x] = (float)n; }
__global__ void k2(float* a, float n) { int i = threadIdx.x; a[i] = n; }
__global__ void k3(unsigned int* out, float* a, int n) { out[threadIdx.x] = (unsigned int)a[n]; }
""",
        [
            {"a": 0, "k1_args": 1},
            {"a": 0, "k2_args": 1},
            {"out": 0, "k3_a": 1, "k3_args": 2},
        ],
        id="cuda-values",
    ),
]


@pytest.mark.parametrize("name, source, slots", KERNELS)
def test_each_kernel_of_a_file_keeps_its_own_numbers(tmp_path, name, source, slots):
    code = _rust(tmp_path, name, source)
    assert [_bindings(code, f"k{n + 1}") for n in range(3)] == slots


def test_a_module_resource_keeps_its_slot_in_every_kernel(tmp_path):
    code = _rust(
        tmp_path,
        "shader.cgl",
        """
StructuredBuffer<float> shared @binding(0);
    @compute fn k1(@group(0) @binding(1) var<storage, read_write> a: array<f32>, texture2D t) {
        a[0] = shared[0] + texelFetch(t, ivec2(0, 0), 0).x;
    }
    @compute fn k2(@group(0) @binding(1) var<storage, read_write> b: array<u32>, utexture2D t) {
        b[0] = u32(shared[0]) + texelFetch(t, ivec2(0, 0), 0).x;
    }
""",
    )
    assert _bindings(code, "k1") == {"shared": 0, "a": 1, "t": 2}
    assert _bindings(code, "k2") == {"shared": 0, "b": 1, "k2_t": 2}


HELPER_KERNELS = [
    (
        "helper.cl",
        """
float scaled(uint j, __global const int* src) { return (float)src[j] * 0.25f; }
__kernel void k1(__global const int* src, __global float* o) { o[0] = scaled(0, src); }
__kernel void k2(__global float* o, __global const int* src) { o[0] = scaled(0, src); }
""",
    ),
    (
        "helper.cu",
        """
__device__ float scaled(int j, const int* src) { return (float)src[j] * 0.25f; }
extern "C" __global__ void k1(const int* src, float* o) { o[0] = scaled(0, src); }
extern "C" __global__ void k2(float* o, const int* src) { o[0] = scaled(0, src); }
""",
    ),
    (
        "helper.metal",
        METAL + """
float scaled(uint j, const device int* src) { return float(src[j]) * 0.25; }
kernel void k1(const device int* src [[buffer(0)]], device float* o [[buffer(1)]]) { o[0] = scaled(0, src); }
kernel void k2(device float* o [[buffer(0)]], const device int* src [[buffer(1)]]) { o[0] = scaled(0, src); }
""",
    ),
]


@pytest.mark.parametrize("name, source", HELPER_KERNELS, ids=lambda value: value[:12])
def test_a_helper_reads_the_buffer_of_the_kernel_that_calls_it(tmp_path, name, source):
    code = _rust(tmp_path, name, source)
    for entry, slot in (("k1", 0), ("k2", 1)):
        body = code[code.index(f"pub fn {entry}(") :]
        argument = re.search(r"= scaled\w*\(0(?: as u32)?, &?(\w+)\)", body)[1]
        assert _bindings(code, entry)[argument] == slot
