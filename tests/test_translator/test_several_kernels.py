"""Files with several entry points in WGSL and Slang output (:mod:`crosstl.translator.codegen.entry_resources`).

The kernels of a Metal, CUDA, HIP or OpenCL C file number their parameters from 0 and often give them the same names.
WGSL output declared one global for each name, so a Metal kernel that binds ``a`` and ``o`` the other way round read
the wrong buffer, and both outputs refused the CUDA, HIP and OpenCL C files.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.registry import get_codegen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.refusals import SlangRefusal, WGSLRefusal

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"
# Each kernel computes ``o = a * factor``; the first two bind ``a`` first and the third binds ``o`` first.
KERNELS = {
    "kernels.metal": METAL + """
kernel void k1(const device float* a [[buffer(0)]], device float* o [[buffer(1)]], constant int& n [[buffer(2)]],
               uint i [[thread_position_in_grid]]) { if (int(i) < n) o[i] = a[i] * 1.0; }
kernel void k2(const device float* a [[buffer(0)]], device float* o [[buffer(1)]], constant int& n [[buffer(2)]],
               uint i [[thread_position_in_grid]]) { if (int(i) < n) o[i] = a[i] * 2.0; }
kernel void k3(device float* o [[buffer(0)]], const device float* a [[buffer(1)]], constant int& n [[buffer(2)]],
               uint i [[thread_position_in_grid]]) { if (int(i) < n) o[i] = a[i] * 3.0; }
""",
    "kernels.cu": (
        """
extern "C" __global__ void k1(const float* a, float* o, int n) { int i = threadIdx.x; if (i < n) o[i] = a[i] * 1.0f; }
extern "C" __global__ void k2(const float* a, float* o, int n) { int i = threadIdx.x; if (i < n) o[i] = a[i] * 2.0f; }
extern "C" __global__ void k3(float* o, const float* a, int n) { int i = threadIdx.x; if (i < n) o[i] = a[i] * 3.0f; }
"""
    ),
    "kernels.cl": (
        """
__kernel void k1(__global const float* a, __global float* o, int n) {
    int i = get_global_id(0); if (i < n) o[i] = a[i] * 1.0f; }
__kernel void k2(__global const float* a, __global float* o, int n) {
    int i = get_global_id(0); if (i < n) o[i] = a[i] * 2.0f; }
__kernel void k3(__global float* o, __global const float* a, int n) {
    int i = get_global_id(0); if (i < n) o[i] = a[i] * 3.0f; }
"""
    ),
}
HELPERS = {
    "helper.cl": (
        """
float scaled(uint j, __global const float* a) { return a[j] * 2.0f; }
__kernel void k1(__global const float* a, __global float* o) { o[0] = scaled(1, a); }
__kernel void k2(__global float* o, __global const float* a) { o[0] = scaled(2, a); }
"""
    ),
    "helper.cu": (
        """
__device__ float scaled(int j, const float* a) { return a[j] * 2.0f; }
extern "C" __global__ void k1(const float* a, float* o) { o[0] = scaled(1, a); }
extern "C" __global__ void k2(float* o, const float* a) { o[0] = scaled(2, a); }
"""
    ),
}
BINDINGS = {
    "wgsl": r"@binding\((\d+)\)\s*var(?:<[^>]*>)? (\w+)",
    "slang": r"\[\[vk::binding\((\d+), 0\)\]\] (?:\w+(?:<[^>]*>)?) (\w+)",
}


def _translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    output = tmp_path / f"out.{backend}"
    output.write_text(code, encoding="utf-8")
    command = {
        "wgsl": ["naga", str(output)],
        "slang": ["slangc", str(output), "-target", "spirv", "-o", f"{output}.spv"],
    }[backend]
    if shutil.which(command[0]):
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    return code


def _slots(code, backend):
    return {name: int(slot) for slot, name in re.findall(BINDINGS[backend], code)}


@pytest.mark.parametrize(
    "name, backend",
    [
        ("kernels.metal", "wgsl"),
        ("kernels.cu", "wgsl"),
        ("kernels.cl", "wgsl"),
        ("kernels.cu", "slang"),
        ("kernels.cl", "slang"),
    ],
)
def test_each_kernel_binds_its_own_buffers(tmp_path, name, backend):
    code = _translate(tmp_path, name, KERNELS[name], backend)
    slots = _slots(code, backend)
    stores = re.findall(r"(\w+)\[i\] = \(?(\w+)\[i\] \* ([123])\.0", code)
    assert [
        (slots[target], slots[operand], factor) for target, operand, factor in stores
    ] == [
        (1, 0, "1"),
        (1, 0, "2"),
        (0, 1, "3"),
    ]
    # The first two kernels declare their buffers alike, and share them.
    assert stores[0][:2] == stores[1][:2] == ("o", "a")
    assert stores[2][:2] == ("k3_o", "k3_a")
    # The value ``n`` follows the two buffers of its kernel.
    assert sorted(slots.values()).count(2) == (1 if name.endswith("metal") else 3)


@pytest.mark.parametrize("backend", ["wgsl", "slang"])
@pytest.mark.parametrize("name", HELPERS)
def test_a_helper_reads_the_buffer_of_the_kernel_that_calls_it(tmp_path, name, backend):
    code = _translate(tmp_path, name, HELPERS[name], backend)
    slots = _slots(code, backend)
    read = {
        function: slots[buffer]
        for function, buffer in re.findall(
            r"(scaled\w*)\([^)]*\)[^{;]*\{\s*return \(?(\w+)\[j\]", code
        )
    }
    called = re.findall(r"(\w+)\[0\] = (scaled\w*)\(", code)
    assert [(slots[target], read[function]) for target, function in called] == [
        (1, 0),
        (0, 1),
    ]


def test_metal_vertex_and_fragment_tables_share_one_group(tmp_path):
    source = METAL + """
struct U { float4x4 mvp; };
struct F { float4 tint; };
struct V { float4 pos [[position]]; float2 uv; };
vertex V vmain(const device float4* verts [[buffer(0)]], constant U& u [[buffer(1)]], uint id [[vertex_id]]) {
    V o; o.pos = u.mvp * verts[id]; o.uv = verts[id].xy; return o; }
fragment float4 fmain(V in [[stage_in]], constant F& f [[buffer(0)]], texture2d<float> tex [[texture(0)]],
                      sampler s [[sampler(0)]]) { return tex.sample(s, in.uv) * f.tint; }
kernel void k(device float* a [[buffer(0)]], texture2d<float> tex [[texture(0)]]) { a[0] = tex.read(uint2(0)).x; }
"""
    slots = _slots(_translate(tmp_path, "shader.metal", source, "wgsl"), "wgsl")
    # The stages of one pipeline bind each slot once; the kernel shares the texture and is a pipeline of its own.
    assert [slots[name] for name in ("verts", "u", "f", "tex", "s")] == [0, 1, 2, 3, 4]
    assert slots["a"] == 0


STAGES = """
shader S {
    compute {
        StructuredBuffer<float> a @binding(0);
        RWStructuredBuffer<float> o @binding(1);
        float at(uint i) { return a[i]; }
        @numthreads(1, 1, 1)
        void main(uvec3 id @ gl_GlobalInvocationID) { o[id.x] = at(id.x); }
    }
    compute {
        RWStructuredBuffer<float> o @binding(0);
        StructuredBuffer<float> a @binding(1);
        float again(uint i) { float a_i = a[i]; { float a = 2.0; a_i *= a; } return a_i; }
        @numthreads(1, 1, 1)
        void main(uvec3 id @ gl_GlobalInvocationID) { o[id.x] = again(id.x); }
    }
}
"""


def test_the_variables_of_two_compute_stages_are_separate(tmp_path):
    code = _translate(tmp_path, "stages.cgl", STAGES, "wgsl")
    assert _slots(code, "wgsl") == {"a": 0, "o": 1, "main_o": 0, "main_a": 1}
    assert "return a[i];" in code
    assert re.search(r"var a_i: f32 = main_a\[i\];", code)
    # A local of the same name stays a local.
    assert re.search(r"var a: f32 = 2\.0;", code)


@pytest.mark.parametrize(
    "backend, refusal", [("wgsl", WGSLRefusal), ("slang", SlangRefusal)]
)
def test_one_kernel_cannot_bind_two_resources_to_a_slot(tmp_path, backend, refusal):
    source = """
    @compute @workgroup_size(1, 1, 1)
    fn k(@group(0) @binding(0) var<storage, read> a: array<f32>,
         @group(0) @binding(0) var<storage, read_write> o: array<f32>) { o[0] = a[0]; }
    """
    if backend == "slang":
        source = source.replace("read> a", "read_write> a")
    with pytest.raises(refusal, match="collision|Conflicting"):
        _translate(tmp_path, "kernel.cgl", source, backend)


def test_a_function_named_like_a_resource_is_renamed(tmp_path):
    source = METAL + """
float scale(float x) { return x * 2.0; }
kernel void first(const device float* a [[buffer(1)]], device float* o [[buffer(0)]]) { o[0] = scale(a[0]); }
kernel void second(const device float* scale [[buffer(1)]], device float* o [[buffer(0)]]) { o[0] = scale[0]; }
"""
    code = _translate(tmp_path, "kernels.metal", source, "wgsl")
    # The host finds the buffer by its own name.
    assert _slots(code, "wgsl") == {"a": 1, "o": 0, "scale": 1}
    assert "= scale_fn(a[0])" in code and "= scale[0]" in code


def test_translating_a_program_leaves_its_tree_alone():
    source = """
shader S {
    compute { void main(StructuredBuffer<float> a @binding(0), RWStructuredBuffer<float> o @binding(1)) {
        o[0] = a[0]; } }
    compute { void main(RWStructuredBuffer<float> o @binding(0), StructuredBuffer<float> a @binding(1)) {
        o[0] = a[0]; } }
}
"""
    tree = Parser(Lexer(source).tokens).parse()
    first = get_codegen("wgsl").generate(tree)
    assert first == get_codegen("wgsl").generate(tree)
    assert [
        [parameter.name for parameter in stage.entry_point.parameters]
        for stage in tree.stages.values()
    ] == [["a", "o"], ["o", "a"]]
