"""Gathers with four offsets: GLSL reads one corner of each footprint, HLSL and Slang another texel at each offset.

GLSL's ``textureGatherOffsets`` takes texel ``T_i0_j0`` of the footprint at offset ``i`` (GLSL 4.60 section 8.9.4), the
last component of a gather there. HLSL's ``GatherRed(s, P, o0, o1, o2, o3)`` takes component ``i`` of the gather at
offset ``i``, which is what DXC writes to DXIL. CrossTL carried both as one operation, so a shader read other texels
after a translation between the two.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.offset_gathers import OffsetGatherUnsupportedError

GLSL = """#version 460
layout(local_size_x = 1) in;
layout(binding = 2) uniform sampler2D tex;
layout(binding = 3) uniform isampler2D itex;
layout(binding = 4) uniform sampler2DShadow depth;
layout(std430, binding = 0) buffer Out { vec4 outp[]; };
layout(std430, binding = 1) buffer Place { vec2 uv[]; };
void main() {
    const ivec2 k[4] = ivec2[4](ivec2(1, 2), ivec2(-3, 4), ivec2(5, -6), ivec2(7, 0));
    vec2 p = uv[0];
    outp[0] = textureGatherOffsets(tex, p, k, 1);
    outp[1] = vec4(textureGatherOffsets(itex, p, k));
    outp[2] = textureGatherOffsets(depth, p, 0.5, k);
}
"""
HLSL = """Texture2D<float4> tex : register(t2);
Texture2D<int4> itex : register(t3);
Texture2D<float> depth : register(t4);
SamplerState smp : register(s0);
SamplerComparisonState cmp : register(s1);
RWStructuredBuffer<float4> outp : register(u0);
RWStructuredBuffer<float2> uv : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float2 p = uv[id.x];
    outp[0] = tex.GatherGreen(smp, p, int2(1, 2), int2(3, 4), int2(5, 6), int2(7, 0));
    outp[1] = float4(itex.GatherRed(smp, p, int2(1, 2), int2(3, 4), int2(5, 6), int2(7, 0)));
    outp[2] = depth.GatherCmpRed(cmp, p, 0.5, int2(1, 2), int2(3, 4), int2(5, 6), int2(7, 0));
}
"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _statement(code, start):
    return next(line.strip() for line in code.splitlines() if start in line)


@pytest.mark.parametrize(
    "target, gather, compared",
    [
        ("hlsl", "tex.GatherGreen(texSampler, p, ", "depth.GatherCmp(depthSampler, p, 0.5, "),
        ("slang", "tex.GatherGreen(p, ", "depth.GatherCmp(p, 0.5, "),
        ("metal", "tex.gather(texSampler, p, ", "depth.gather_compare(depthSampler, p, 0.5, "),
        ("glsl", "textureGatherOffset(tex, p, ", "textureGatherOffset(depth, p, 0.5, "),
        ("wgsl", "textureGather(1, tex, tex_sampler, p, ", "textureGatherCompare(depth, depth_sampler, p, 0.5, "),
    ],
)  # fmt: skip
def test_a_glsl_gather_reads_the_first_texel_of_every_footprint(
    tmp_path, target, gather, compared
):
    code = _translate(tmp_path, GLSL, ".comp", target)

    for call in (gather, compared):
        statement = _statement(code, call)
        assert statement.count(call) == 4
        assert statement.count(").w") == 4
        assert not any(f").{lane}" in statement for lane in "xyz")


def test_a_glsl_gather_keeps_its_integer_texels(tmp_path):
    assert "int4(itex.Gather(" in _translate(tmp_path, GLSL, ".comp", "hlsl")
    assert "int4(itex.Gather(" in _translate(tmp_path, GLSL, ".comp", "slang")
    assert "vec4<i32>(textureGather(0, itex," in _translate(
        tmp_path, GLSL, ".comp", "wgsl"
    )


def test_wgsl_gets_the_offsets_of_a_constant_array_as_constants(tmp_path):
    statement = _statement(
        _translate(tmp_path, GLSL, ".comp", "wgsl"), "textureGather(1"
    )

    for offset in ("(1, 2)", "(-3, 4)", "(5, -6)", "(7, 0)"):
        assert f"vec2<i32>{offset}).w" in statement


def test_spirv_takes_the_last_component_where_the_offsets_vary(tmp_path):
    source = GLSL.replace("const ivec2 k", "ivec2 k").replace(
        "vec2 p = uv[0];", "vec2 p = uv[0]; k[1].x = int(p.x);"
    )
    code = _translate(tmp_path, source, ".comp", "spirv")

    gathers = [
        line.split()[0] for line in code.splitlines() if "= OpImageGather " in line
    ]
    assert len(gathers) == 8
    lanes = [
        line.split()[-1]
        for line in code.splitlines()
        if "= OpCompositeExtract " in line and line.split()[-2] in gathers
    ]
    assert lanes == ["3"] * 8


def test_hlsl_and_slang_gathers_take_another_component_at_each_offset(tmp_path):
    for suffix in (".hlsl", ".slang"):
        source = HLSL
        if suffix == ".slang":
            source = source.replace("[numthreads", '[shader("compute")]\n[numthreads')
        code = _translate(tmp_path, source, suffix, "crossgl")

        assert "textureGatherOffsets" not in code
        for call in (
            "vec4(textureGatherOffset(tex, smp, p, ivec2(1, 2), 1).x, ",
            "textureGatherOffset(tex, smp, p, ivec2(3, 4), 1).y, ",
            "textureGatherOffset(tex, smp, p, ivec2(5, 6), 1).z, ",
            "textureGatherOffset(tex, smp, p, ivec2(7, 0), 1).w)",
            "ivec4(textureGatherOffset(itex, smp, p, ivec2(1, 2), 0).x, ",
            "vec4(textureGatherCompareOffset(depth, cmp, p, 0.5, ivec2(1, 2)).x, ",
        ):
            assert call in code


def test_a_status_is_that_of_the_first_gather(tmp_path):
    source = HLSL.replace("float2 p = uv[id.x];", "float2 p = uv[id.x]; uint status;")
    source = source.replace(
        "tex.GatherGreen(smp, p, int2(1, 2), int2(3, 4), int2(5, 6), int2(7, 0))",
        "tex.GatherGreen(smp, p, int2(1, 2), int2(3, 4), int2(5, 6), int2(7, 0), status)",
    )
    code = _translate(tmp_path, source, ".hlsl", "crossgl")

    assert (
        "(status = uint(textureResidency(textureGatherOffset(tex, smp, p, ivec2(1, 2), 1), "
        "crosstl_status_texel_0)), vec4(crosstl_status_texel_0.x, "
        "textureGatherOffset(tex, smp, p, ivec2(3, 4), 1).y, "
    ) in code


def test_an_operand_with_a_side_effect_is_not_repeated(tmp_path):
    source = GLSL.replace("vec2 p = uv[0];", "vec2 p = uv[0]; int n = 0;").replace(
        "textureGatherOffsets(depth, p, 0.5, k)",
        "textureGatherOffsets(depth, uv[n++], 0.5, k)",
    )
    with pytest.raises(OffsetGatherUnsupportedError, match="free of side effects"):
        _translate(tmp_path, source, ".comp", "wgsl")


@pytest.mark.parametrize(
    "target, command",
    [
        ("hlsl", ["dxc", "-T", "cs_6_2", "-E", "CSMain"]),
        ("slang", ["slangc", "-target", "spirv-asm"]),
        ("wgsl", ["naga"]),
    ],
)
@pytest.mark.parametrize("suffix, source", [(".comp", GLSL), (".hlsl", HLSL)])
def test_the_target_compiler_accepts_the_gathers(
    tmp_path, suffix, source, target, command
):
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    path = tmp_path / f"out.{target}"
    path.write_text(_translate(tmp_path, source, suffix, target))
    completed = subprocess.run([*command, str(path)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
