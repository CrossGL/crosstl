"""Entry points of one module that each bind their own resource to one slot."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.spirv_hlsl_registers import HlslRegisterOverlapError
from tests.kernel_value_helpers import VALUE_TARGETS, run_code
from tools.coverage import validators

HLSL = """
cbuffer Scale : register(b0) { float k; };
cbuffer Count : register(b0) { uint n; };
RWStructuredBuffer<float> a : register(u1);
RWStructuredBuffer<uint> b : register(u1);
RWStructuredBuffer<uint> unread : register(u1);
float scaled(float v) { return v * k; }
[shader("compute")] [numthreads(1, 1, 1)] void first() { a[0] = scaled(a[1]); }
[shader("compute")] [numthreads(1, 1, 1)] void second() { b[0] = b[1] + n; }
[shader("compute")] [numthreads(1, 1, 1)] void third() { b[0] = n; }
"""
WGSL = """
@group(0) @binding(0) var<uniform> k: vec4<f32>;
@group(0) @binding(0) var<uniform> n: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<u32>;
fn scaled(v: f32) -> f32 { return v * k.x; }
@compute @workgroup_size(1) fn first() { a[0] = scaled(a[1]); }
@compute @workgroup_size(1) fn second() { b[0] = b[1] + n.x; }
@compute @workgroup_size(1) fn third() { b[0] = n.x; }
"""
SLANG = """
[[vk::binding(0, 0)]] cbuffer Scale : register(b0) { float k; };
[[vk::binding(0, 0)]] cbuffer Count : register(b0) { uint n; };
[[vk::binding(1, 0)]] RWStructuredBuffer<float> a : register(u1);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> b : register(u1);
[shader("compute")] [numthreads(1, 1, 1)] void first() { a[0] = a[1] * k; }
[shader("compute")] [numthreads(1, 1, 1)] void second() { b[0] = b[1] + n; }
[shader("compute")] [numthreads(1, 1, 1)] void third() { b[0] = n; }
"""
PROGRAMS = {".hlsl": HLSL, ".wgsl": WGSL, ".slang": SLANG}
LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}


def _write(tmp_path, suffix, source):
    path = tmp_path / f"module{suffix}"
    path.write_text(source)
    return str(path)


def _translate(path, target, stage="compute", **options):
    code = crosstl.translate(path, target, format_output=False, **options)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", ["directx", "metal", "slang", "vulkan", "wgsl"])
@pytest.mark.parametrize("suffix", PROGRAMS)
def test_one_module_holds_all_entries(tmp_path, suffix, target):
    code = _translate(_write(tmp_path, suffix, PROGRAMS[suffix]), target)
    assert "unread" not in code
    if target == "metal":
        kernels = re.findall(r"^kernel void (\w+)\((.*)\)", code, re.MULTILINE)
        assert [name for name, _ in kernels] == ["first", "second", "third"]
        for _, parameters in kernels:
            slots = re.findall(r"\[\[buffer\(\d+\)\]\]", parameters)
            assert len(slots) == len(set(slots)) == 2
    if target == "wgsl":
        assert len(re.findall(r"@binding\(1\)", code)) == 2


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang", "wgsl"])
@pytest.mark.parametrize("suffix", PROGRAMS)
def test_each_entry_uses_its_own_resources(tmp_path, suffix, target):
    path = _write(tmp_path, suffix, PROGRAMS[suffix])
    for entry, buffers, expected in (
        ("first", [("f", [2.5]), ("f", [0.0, 3.0])], 7.5),
        ("second", [("I", [4]), ("I", [0, 5])], 9),
    ):
        buffers[0][1].extend([0] * 3)
        code = _translate(path, target, entry_point=entry)
        _, results = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1)
        assert results[0] == expected


def test_a_resource_that_two_entries_share_keeps_the_refusal(tmp_path):
    source = """
RWStructuredBuffer<float> a : register(u0);
RWStructuredBuffer<uint> b : register(u0);
[shader("compute")] [numthreads(1, 1, 1)] void first() { a[0] = 1.5; }
[shader("compute")] [numthreads(1, 1, 1)] void second() { a[1] = 2.5; b[0] = 2; }
"""
    with pytest.raises(HlslRegisterOverlapError, match="'a' and 'b'"):
        crosstl.translate(_write(tmp_path, ".hlsl", source), "vulkan")


STAGES = """
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }
@group(0) @binding(0) var<uniform> m: mat4x4<f32>;
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(0) var<storage, read> list: array<vec4<f32>>;
@group(0) @binding(1) var s: sampler;
fn color(uv: vec2<f32>) -> vec4<f32> { return textureSample(t, s, uv); }
@vertex fn vs(@location(0) p: vec4<f32>) -> V { return V(m * p, p.xy); }
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return color(v.uv); }
@fragment fn fs_list(v: V) -> @location(0) vec4<f32> { return list[u32(v.uv.x)]; }
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "metal"])
def test_stages_bind_their_own_resources(tmp_path, target):
    code = _translate(_write(tmp_path, ".wgsl", STAGES), target, None)
    if target == "vulkan":
        assert len(re.findall(r"OpDecorate %\w+ Binding 0$", code, re.MULTILINE)) == 3
    if target == "wgsl":
        assert len(re.findall(r"@binding\(0\)", code)) == 3


# A register is a slot of one stage in Direct3D and Metal, and of the whole pipeline elsewhere.
REGISTERS = """
Texture2D<float4> a : register(t0);
Texture2D<float4> b : register(t0);
[shader("vertex")] float4 vs(float4 p : POSITION) : SV_Position { return p + a[uint2(0, 0)]; }
[shader("pixel")] float4 fs(float4 p : SV_Position) : SV_Target { return b[uint2(p.xy)]; }
"""


def test_stages_that_share_a_register(tmp_path):
    path = _write(tmp_path, ".hlsl", REGISTERS)
    code = crosstl.translate(path, "metal", format_output=False)
    assert re.findall(r"texture2d<float> (\w) \[\[texture\(0\)\]\]", code) == ["a", "b"]
    with pytest.raises(HlslRegisterOverlapError):
        crosstl.translate(path, "vulkan")


def test_kernels_of_a_spirv_module_whose_buffers_have_one_name(tmp_path):
    kernels = "".join(
        f"kernel void {name}(device float* o [[buffer(0)]]) {{ o[0] = {value}; }}\n"
        for name, value in (("first", 1.5), ("second", 2.5))
    )
    module = crosstl.translate(
        _write(tmp_path, ".metal", kernels), "vulkan", format_output=False
    )
    path = _write(tmp_path, ".spvasm", module)
    for target in ("directx", "metal", "slang", "vulkan", "wgsl"):
        code = _translate(path, target)
        assert "1.5" in code and "2.5" in code
    for entry, expected in (("first", 1.5), ("second", 2.5)):
        code = _translate(path, "vulkan", entry_point=entry)
        assert run_code(tmp_path, None, code, [("f", [0.0])], 1) == [[expected]]
