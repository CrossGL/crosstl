"""``device T&`` structure arguments of Metal entry points are buffers, not stage inputs."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.source_registry import SOURCE_REGISTRY, register_default_sources

GRAPHICS = """#include <metal_stdlib>
using namespace metal;
struct Params { float4x4 transform; float3 color; uint index; };
struct VOut { float4 position [[position]]; float3 color; };
vertex VOut v(const device Params& params [[buffer(1)]], uint vid [[vertex_id]]) {
    VOut out;
    out.position = params.transform * float4(float(vid), 0.0, 0.0, 1.0);
    out.color = params.color;
    return out;
}
fragment float4 f(VOut in [[stage_in]], device Params& state [[buffer(1)]]) {
    state.index = 3u;
    return float4(in.color * state.color, 1.0);
}
"""
COMPUTE = """#include <metal_stdlib>
using namespace metal;
struct Params { float scale; uint count; };
void accumulate(device Params& target, float value) { target.scale += value; }
kernel void k(device float& total [[buffer(0)]], device Params& params [[buffer(1)]],
              device float* values [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    values[i] = values[i] * params.scale;
    if (i == 0) {
        total = float(params.count);
        accumulate(params, 1.0);
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_hlsl_binds_structure_references_as_structured_buffers(tmp_path):
    hlsl = translate(tmp_path, GRAPHICS, "directx")
    # Metal puts `index` after 16 bytes of `color` and HLSL after 12, so the buffers' element declares the padding.
    layout = re.search(r"struct Params_layout \{(.*?)\};", hlsl, re.S).group(1)
    assert [member.strip() for member in layout.split(";")[:-1]] == [
        "float4x4 transform",
        "float3 color",
        "uint padding0",
        "uint index",
        "uint padding1[3]",
    ]
    assert "\nStructuredBuffer<Params_layout> params : register(t1);" in hlsl
    assert "RWStructuredBuffer<Params_layout> state : register(u1);" in hlsl
    assert "state[0].index = 3u;" in hlsl
    # The references used to be stage inputs: `const Params params` and `inout Params state`.
    assert "const Params params" not in hlsl and "inout Params" not in hlsl
    if shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(hlsl)
        _run(["dxc", "-T", "vs_6_0", "-E", "VSMain", "out.hlsl"], tmp_path)
        _run(["dxc", "-T", "ps_6_0", "-E", "PSMain", "out.hlsl"], tmp_path)


def test_glsl_binds_structure_references_as_storage_blocks(tmp_path):
    glsl = translate(tmp_path, GRAPHICS, "opengl")
    assert "readonly buffer paramsBuffer { uint params[]; };" in glsl
    assert "state[((uint(0) * 24u) + 20u)] = uint(3u);" in glsl
    # The members used to be vertex inputs, and `state.color` read the varying.
    assert "in mat4 transform;" not in glsl
    assert "(color * vec3(uintBitsToFloat(state[" in glsl
    if shutil.which("glslangValidator"):
        (tmp_path / "out.glsl").write_text(glsl)
        _run(["glslangValidator", "-S", "vert", "out.glsl"], tmp_path)
        _run(["glslangValidator", "-S", "frag", "out.glsl"], tmp_path)


@pytest.mark.parametrize("source", [GRAPHICS, COMPUTE], ids=["graphics", "compute"])
def test_spirv_reads_structure_references_from_storage_buffers(tmp_path, source):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    spirv = crosstl.translate(str(path), backend="vulkan", format_output=False)
    names = {
        name: identifier
        for identifier, name in re.findall(r'OpName (%\d+) "(\w+)"', spirv)
    }
    # The argument is a buffer block variable; the structure used to be read from Input variables, one per member.
    argument = "params"
    block = names[f"{argument}Buffer"]
    assert re.search(rf"OpDecorate {block} (?:BufferBlock|Block)\n", spirv)
    variable = re.search(rf"{names[argument]} = OpVariable (%\d+) (\w+)", spirv)
    assert variable is not None and variable.group(2) in ("Uniform", "StorageBuffer")
    pointers = re.findall(r"= OpTypePointer Input (%\d+)", spirv)
    assert not set(pointers) & {
        identifier for name, identifier in names.items() if name.startswith("Params")
    }
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "out.spvasm").write_text(spirv)
        _run(
            ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "o.spv"],
            tmp_path,
        )
        _run(["spirv-val", "--target-env", "vulkan1.1", "o.spv"], tmp_path)


def test_helpers_write_the_buffer_element(tmp_path):
    hlsl = translate(tmp_path, COMPUTE, "directx")
    assert "RWStructuredBuffer<Params> params : register(u1);" in hlsl
    assert "params[0].scale += value;" in hlsl
    assert "accumulate(1.0);" in hlsl
    # Scalar references keep their existing lowering.
    assert "RWStructuredBuffer<float> total : register(u0);" in hlsl


def test_metal_keeps_the_references(tmp_path):
    metal = translate(tmp_path, GRAPHICS, "metal")
    assert "device Params& state [[buffer(1)]]" in metal


def test_a_local_with_the_argument_name_gets_its_own_name(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device uint& count [[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    count = i;
    for (uint j = 0; j < 2; j++) {
        uint count = j * 2;
        out[i] += count;
    }
    out[i] += count;
}
"""
    hlsl = translate(tmp_path, source, "directx")
    assert "count[0] = i;" in hlsl
    assert "uint count_1 = (j * 2);" in hlsl
    assert "out_[i] += count_1;" in hlsl
    assert "out_[i] += count[0];" in hlsl
    if shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(hlsl)
        _run(["dxc", "-T", "cs_6_0", "-E", "CSMain", "out.hlsl"], tmp_path)


def test_argument_buffers_are_left_to_the_generators():
    # A structure with resource or [[id(n)]] members is an argument buffer, not plain data.
    from crosstl.translator import ast as A
    from crosstl.translator.semantics.device_references import (
        lower_device_references,
    )

    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader s {\n"
        "    struct Args { texture2D t @id(0); uint k @id(1); };\n"
        "    struct Plain { vec4 v; mat3 m; float w[2]; };\n"
        "    struct Nested { Plain p; uint n; };\n"
        "    fragment {\n"
        "        vec4 main(device Args& a @buffer(0), device Nested& n @buffer(1)) @gl_FragColor {\n"
        "            return n.p.v;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    assert lower_device_references(program, "directx") == 1
    (stage,) = program.stages.values()
    args, nested = stage.entry_point.parameters
    assert isinstance(args.param_type, A.ReferenceType)
    assert nested.param_type.name == "RWStructuredBuffer"


VALUES = """#include <metal_stdlib>
using namespace metal;
void raise(device float& target, float value) { target += value; }
kernel void k(device float& total [[buffer(0)]], const device int& count [[buffer(1)]],
              device float4& color [[buffer(2)]], device float2x2& turn [[buffer(3)]],
              device float* out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    total += float(count);
    color.y = turn[1].x;
    turn = turn * 2.0;
    raise(total, 1.0);
    out[i] = total;
}
"""


@pytest.mark.parametrize(
    ("target", "tool", "count"),
    (
        ("wgsl", ["naga"], "var<storage, read> count: array<i32>;"),
        (
            "slang",
            ["slangc", "-target", "spirv", "-o", "out.spv"],
            "StructuredBuffer<int> count",
        ),
    ),
)
def test_references_to_values_are_buffers(tmp_path, target, tool, count):
    """WGSL declared them as stage inputs without a built-in, and Slang refused them."""
    code = translate(tmp_path, VALUES, target)
    assert count in code
    assert re.search(r"total\[0u?\] \+= ", code) or "total[0u] = " in code
    if shutil.which(tool[0]) is None:
        pytest.skip(f"{tool[0]} is not installed")
    (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
    _run([tool[0], f"out.{target}", *tool[1:]], tmp_path)


TWICE = """
#include <metal_stdlib>
using namespace metal;
struct Camera { float4x4 view; float4 planes[2]; };
struct Frame { Camera main; Camera shadows[3]; uint count; };
struct V { float4 position [[position]]; };
fragment float4 heat(V in [[stage_in]], device Frame& frame [[buffer(1)]], const device Frame& last [[buffer(2)]]) {
    frame.count += 1;
    return in.position + frame.shadows[1].planes[0] + last.main.planes[1];
}
"""


@pytest.mark.parametrize(
    "target, expected",
    [
        ("directx", r"RWStructuredBuffer<\w+> frame"),
        ("opengl", r"buffer frameBuffer"),
        ("wgsl", r"var<storage, read_write> frame"),
        ("slang", r"RWStructuredBuffer<.*> frame"),
    ],
)
def test_a_structure_that_holds_another_twice_is_a_buffer(tmp_path, target, expected):
    path = tmp_path / "twice.metal"
    path.write_text(TWICE)
    code = crosstl.translate(str(path), target, format_output=False)
    assert re.search(expected, code), code
    assert not re.search(r"\binout\s+Frame\b|\bin\s+Frame\b", code)
