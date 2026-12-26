"""HLSL registers that several entry points use for different resources.

Direct3D binds registers per pipeline and DXC checks the resources of one entry point at a time. The generator refused
two kernels whose constant buffers are both at ``b0``: "Conflicting DirectX resource binding".
"""

import re
import shutil
import subprocess

import pytest

import crosstl

BLOCKS = """shader P {
  RWStructuredBuffer<float> o @binding(0);
  @buffer_layout(std430) cbuffer A @binding(0) { float a[4]; }
  @buffer_layout(std430) cbuffer B @binding(0) { float b[3]; uint n; }
  float pick(uint i) { return b[i]; }
"""
KERNELS = """
  compute first { @numthreads(1, 1, 1) void first() { o[0] = %s; } }
  compute second { @numthreads(1, 1, 1) void second() { o[0] = %s; } }
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct A { packed_float3 p; float q[3]; };
struct B { uint n; float w[5]; };
kernel void first(constant A& a [[buffer(0)]], device float* o [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { o[i] = a.q[i] + a.p.x; }
kernel void second(constant B& b [[buffer(0)]], device float* o [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) { o[i] = b.w[i] + float(b.n); }
"""
LOCAL_OF_A_RESOURCES_NAME = """#include <metal_stdlib>
using namespace metal;
kernel void copy(device const float* x [[buffer(1)]], device char* out [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) { ((device uint*)out)[i] = uint(x[i]); }
kernel void sum(device const float* weights [[buffer(1)]], device char* out [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    float total = 0.0f;
    for (uint k = 0; k < 4; ++k) { const float x = weights[i + k]; total += x * x; }
    ((device float*)out)[i] = total;
}
"""
VALUE_OF_A_BUFFERS_NAME = """#include <metal_stdlib>
using namespace metal;
float load(device const char* p, uint at, uint type) {
  if (type == 0) return float(*reinterpret_cast<device const uchar*>(p + at));
  return *reinterpret_cast<device const float*>(p + at);
}
kernel void strided(device char* out [[buffer(0)]], device const char* input [[buffer(1)]],
                    constant long* sizes [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  reinterpret_cast<device float*>(out)[i] = load(input, i * uint(sizes[0]), 1);
}
kernel void cast(device char* out [[buffer(0)]], device const char* input [[buffer(1)]],
                 device const char* other [[buffer(2)]], constant uint4& sizes [[buffer(4)]],
                 uint i [[thread_position_in_grid]]) {
  reinterpret_cast<device float*>(out)[i] = load(input, i * sizes.x, sizes.z) + load(other, i * sizes.y, sizes.w);
}
"""
STAGES = """shader P {
  cbuffer Camera @binding(0) { mat4 view; }
  cbuffer Material @binding(0) { vec4 color; }
  struct V { vec4 position @gl_Position; }
  vertex { V main(vec3 p @POSITION) { V v; v.position = view * vec4(p, 1.0); return v; } }
  fragment { vec4 main(V v) @gl_FragColor { return color; } }
}
"""
RAYS = """shader P {
  cbuffer A @binding(0) { vec4 a; }
  cbuffer B @binding(0) { vec4 b; }
  struct Payload { vec4 color; }
  ray_generation { void main() { vec4 value = a; } }
  ray_miss { void main(inout Payload p @ray_payload) { p.color = b; } }
}
"""


def translate(tmp_path, source, suffix="cgl"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def assert_compiles(tmp_path, code, **entries):
    if shutil.which("dxc") is None:
        return
    path = tmp_path / "program.hlsl"
    path.write_text(code, encoding="utf-8")
    for entry, profile in entries.items():
        for target in ([], ["-spirv"]):
            output = str(tmp_path / "program.out")
            command = ["dxc", "-T", profile, "-E", entry, *target, str(path)]
            run = subprocess.run(
                [*command, "-Fo", output], capture_output=True, text=True, check=False
            )
            assert run.returncode == 0, run.stderr


def body(code, entry):
    return re.search(rf"void {entry}\([^)]*\) \{{\n(.*?)\n\}}", code, re.S).group(1)


def test_each_kernel_copies_only_the_block_that_it_reads(tmp_path):
    code = translate(tmp_path, BLOCKS + KERNELS % ("a[1]", "pick(n)"))
    assert len(re.findall(r"cbuffer \w+ : register\(b0\)", code)) == 2, code
    first, second = body(code, "CSMain"), body(code, "CSMain_2")
    assert "__crossgl_load_A();" in first and "__crossgl_load_B();" not in first
    assert "__crossgl_load_B();" in second and "__crossgl_load_A();" not in second
    assert_compiles(tmp_path, code, CSMain="cs_6_0", CSMain_2="cs_6_0")


def test_metal_kernels_reuse_their_buffer_indices(tmp_path):
    code = translate(tmp_path, METAL, "metal")
    assert len(re.findall(r"cbuffer \w+ : register\(b0\)", code)) == 2, code
    assert body(code, "CSMain").count("__crossgl_load_") == 1
    assert body(code, "CSMain_2").count("__crossgl_load_") == 1
    assert_compiles(tmp_path, code, CSMain="cs_6_0", CSMain_2="cs_6_0")


def test_a_local_of_a_resources_name_uses_no_register(tmp_path):
    """llama.cpp's convolutions bind ``x`` in one kernel and declare a local ``x`` in the loop of another."""
    code = translate(tmp_path, LOCAL_OF_A_RESOURCES_NAME, "metal")
    assert re.findall(r"(\w+) : register\(t1\)", code) == ["x", "weights"], code
    assert_compiles(tmp_path, code, CSMain="cs_6_0", CSMain_2="cs_6_0")


def test_a_value_named_like_another_kernels_buffer_uses_no_buffer_register(tmp_path):
    """PyTorch's ternary kernels take ``constant uint4& sizes`` where its unary ones bind a buffer ``sizes``."""
    code = translate(tmp_path, VALUE_OF_A_BUFFERS_NAME, "metal")
    assert re.findall(r"(\w+) : register\(t2\)", code) == ["sizes", "other"], code
    assert_compiles(tmp_path, code, CSMain="cs_6_2", CSMain_2="cs_6_2")


def test_vertex_and_pixel_shader_have_their_own_blocks(tmp_path):
    code = translate(tmp_path, STAGES)
    assert len(re.findall(r"cbuffer \w+ : register\(b0\)", code)) == 2, code
    assert_compiles(tmp_path, code, VSMain="vs_6_0", PSMain="ps_6_0")


@pytest.mark.parametrize(
    "source",
    [
        # One kernel reads both blocks, one of them through a function.
        BLOCKS + KERNELS % ("a[1] + pick(0u)", "a[2]"),
        # No kernel reads the second block.
        BLOCKS + KERNELS % ("a[1]", "a[2]"),
        # DXC compiles a ray tracing library as a whole.
        RAYS,
    ],
    ids=["both", "unused", "library"],
)
def test_a_register_that_one_compilation_uses_twice_is_refused(tmp_path, source):
    with pytest.raises(ValueError, match="Conflicting DirectX resource binding"):
        translate(tmp_path, source)
