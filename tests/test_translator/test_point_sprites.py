"""Direct3D draws a point as one pixel, so HLSL output that reads ``gl_PointCoord`` gets a stage that expands points.

See :mod:`crosstl.translator.semantics.point_sprites`.
"""

import json
import os
import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError
from tests.test_translator.test_hlsl_linked_registers import _registers
from tests.test_translator.test_memory_pointers import _vulkan_runtime

RECORD = "// crosstl-point-sprites: "
METAL = """#include <metal_stdlib>
using namespace metal;
struct IO { float4 position [[position]]; float size [[point_size]]; float2 tint; };
vertex IO vs(uint i [[vertex_id]]) {
    IO o; o.position = float4(0.5, 0.25, 0.25, 2.0); o.size = 3; o.tint = float2(7, 9); return o;
}
fragment float4 fs(IO in [[stage_in]], float2 uv [[point_coord]]) { return float4(uv, in.tint); }
"""
# The structures of the two stages differ, and the pixel shader reads what the rasterizer had from the point.
APART = """#include <metal_stdlib>
using namespace metal;
struct Out {
    float4 position [[position]]; float size [[point_size]]; float3 tint [[user(tint)]];
    float clip [[clip_distance]] [2]; float extra [[user(extra)]];
};
struct In { float extra [[user(extra)]]; float3 tint [[user(tint)]]; };
vertex Out vs(uint i [[vertex_id]], constant float4* p [[buffer(0)]]) {
    Out o; o.position = p[i]; o.size = 3; o.tint = p[i].xyz; o.clip[0] = p[i].x; o.clip[1] = 1; o.extra = 2; return o;
}
fragment float4 fs(In in [[stage_in]], float2 uv [[point_coord]], constant float& k [[buffer(0)]],
                   uint id [[primitive_id]], float4 at [[position]], bool f [[front_facing]]) {
    return float4(in.tint * in.extra, uv.x) * k + float(id) + at + (f ? 1 : 0);
}
"""
PLAIN = """#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint i [[vertex_id]]) { return float4(i); }
fragment float4 fs(float2 uv [[point_coord]]) { return float4(uv, 0, 1); }
"""
# Triangles of the same file have a pipeline without the stage, and two pixel shaders have one each.
SEVERAL = """#include <metal_stdlib>
using namespace metal;
struct A { float4 position [[position]]; float size [[point_size]]; float3 tint; };
struct B { float4 position [[position]]; float2 at; };
vertex B triangles(uint i [[vertex_id]]) { B o; o.position = float4(i); o.at = i; return o; }
vertex A points(uint i [[vertex_id]]) { A o; o.position = float4(i); o.size = 3; o.tint = i; return o; }
fragment float4 plain(B in [[stage_in]]) { return float4(in.at, 0, 1); }
fragment float4 disc(A in [[stage_in]], float2 uv [[point_coord]]) {
    if (length(uv - 0.5) > 0.5) discard_fragment();
    return float4(in.tint, 1);
}
fragment float4 square(A in [[stage_in]], float2 uv [[point_coord]]) { return float4(in.tint, uv.x); }
"""
GLSL = """#version 450
layout(binding = 0) uniform sampler2D map;
layout(location = 0) in float grad;
layout(location = 1) flat in ivec2 id;
layout(location = 0) out vec4 c;
void main() { c = texture(map, gl_PointCoord) * grad + float(id.x); }
"""
SLANG = """
struct V { float4 p : SV_Position; float s : SV_PointSize; float3 c : COLOR; };
[shader("vertex")] V vs(uint i : SV_VertexID) { V o; o.p = float4(i, 0, 0, 1); o.s = 4; o.c = 1; return o; }
[shader("fragment")] float4 fs(V v, float2 at : SV_PointCoord) : SV_Target { return float4(v.c * at.x, 1); }
"""
WITH_GEOMETRY = """shader Taken {
    struct P { vec4 position @gl_Position; };
    vertex { P main(vec4 p @location(0)) { P o; o.position = p; return o; } }
    geometry {
        @ maxvertexcount(1)
        void main(point P v[1], inout PointStream<P> s) { s.Append(v[0]); }
    }
    fragment { vec4 main(vec2 at @gl_PointCoord) @gl_FragColor { return vec4(at, 0.0, 1.0); } }
}
"""


def _hlsl(tmp_path, source, suffix):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), "directx", format_output=False)


def _record(code):
    [line] = [each for each in code.splitlines() if each.startswith(RECORD)]
    return json.loads(line[len(RECORD) :])


@pytest.mark.parametrize(
    "source, suffix, fields",
    [
        (METAL, "metal", {"tint": "TEXCOORD0", "size": "PSIZE"}),
        (PLAIN, "metal", {}),
        (GLSL, "frag", {"grad": "TEXCOORD0", "id": "TEXCOORD1", "size": "PSIZE"}),
        (SLANG, "slang", {"c": "COLOR", "size": "PSIZE"}),
    ],
    ids=["metal", "position-only", "glsl", "slang"],
)
def test_a_stage_expands_each_point(tmp_path, source, suffix, fields):
    code = _hlsl(tmp_path, source, suffix)
    received = re.search(r"struct PointSpriteInput\s*\{(.*?)\}", code, re.S).group(1)
    semantics = dict(re.findall(r"(\w+)\s*:\s*(\w+);", received))
    assert {name: found.upper() for name, found in semantics.items()} == {
        **fields,
        "position": "SV_POSITION",
    }
    assert "[maxvertexcount(4)]" in code
    assert "point PointSpriteInput center[1]" in code
    assert re.search(r"float2 \w+\s*:\s*POINTCOORD", code), code
    record = _record(code)
    assert record["stages"] == [{"fragment": "PSMain", "geometry": "GSMain"}]
    viewport = record["viewport"]
    assert viewport["unit"] == "pixels" and viewport["space"] == 0
    assert re.search(
        rf"cbuffer {viewport['buffer']} : register\({viewport['register']}\)", code
    )


def test_what_the_vertex_shader_wrote_passes_through(tmp_path):
    code = _hlsl(tmp_path, APART, "metal")
    sent = re.search(r"struct PointSpriteOutput\s*\{(.*?)\}", code, re.S).group(1)
    assert re.findall(r":\s*(\w+);", sent) == [
        "TEXCOORD1",
        "TEXCOORD0",
        "POINTCOORD",
        "SV_PrimitiveID",
        "SV_POSITION",
        "SV_ClipDistance",
    ]
    assert re.search(r"uint primitive\s*:\s*SV_PrimitiveID\)", code), code


def test_each_pixel_shader_has_its_own_stage(tmp_path):
    code = _hlsl(tmp_path, SEVERAL, "metal")
    assert _record(code)["stages"] == [
        {"fragment": "PSMain_2", "geometry": "GSMain"},
        {"fragment": "PSMain_3", "geometry": "GSMain_2"},
    ]
    assert code.count("cbuffer PointSpriteViewport") == 1


def test_other_programs_and_targets_have_no_such_stage(tmp_path):
    without = METAL.replace(", float2 uv [[point_coord]]", "").replace("uv,", "0, 0,")
    assert "point-sprites" not in _hlsl(tmp_path, without, "metal")
    path = tmp_path / "shader.metal"
    path.write_text(METAL)
    for target in ("opengl", "metal", "slang", "vulkan"):
        code = crosstl.translate(str(path), target, format_output=False)
        assert "PointSprite" not in code


def test_a_program_with_its_own_geometry_shader_is_refused(tmp_path):
    with pytest.raises(BuiltinValueUnsupportedError, match="gl_PointCoord"):
        _hlsl(tmp_path, WITH_GEOMETRY, "cgl")


def test_the_record_survives_formatting(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(SEVERAL)
    assert _record(crosstl.translate(str(path), "directx"))["schemaVersion"] == 1


@pytest.mark.skipif(shutil.which("dxc") is None, reason="DXC is not installed")
@pytest.mark.parametrize(
    "source, suffix, vertex, pixel",
    [
        (METAL, "metal", 3, 4),
        (APART, "metal", 6, 5),
        (PLAIN, "metal", 1, 1),
        (GLSL, "frag", None, 3),
        (SLANG, "slang", 3, 4),
    ],
    ids=["metal", "apart", "position-only", "glsl", "slang"],
)
def test_the_stages_link_by_register(tmp_path, source, suffix, vertex, pixel):
    code = _hlsl(tmp_path, source, suffix)
    pairs = [("GSMain", "PSMain", pixel)]
    if vertex:
        pairs.append(("VSMain", "GSMain", vertex))
    for writer, reader, count in pairs:
        written = _registers(tmp_path, code, writer, "Output")
        read = _registers(tmp_path, code, reader, "Input")
        read.pop(("SV_ISFRONTFACE", "0"), None)  # The rasterizer writes it.
        assert len(read) == count, read
        assert read.items() <= written.items(), (written, read)


@pytest.mark.skipif(
    not all(map(shutil.which, ("dxc", "glslangValidator"))),
    reason="DXC or glslang is not installed",
)
def test_the_pixels_are_those_of_a_point(tmp_path):
    """lavapipe draws the three HLSL stages, and a point of three pixels with GLSL's own ``gl_PointCoord``."""
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("No Vulkan device")
    code, count = re.subn(
        r"cbuffer PointSpriteViewport[^}]*\};",
        "static const float2 point_sprite_viewport = float2(4, 4);",
        _hlsl(tmp_path, METAL, "metal"),
    )
    assert count == 1
    hlsl = tmp_path / "sprite.hlsl"
    hlsl.write_text(code)

    def run(*command):
        result = subprocess.run(
            list(map(str, command)),
            capture_output=True,
            text=True,
            env={**os.environ, **env},
        )
        assert result.returncode == 0, result.stdout + result.stderr

    main = "-fspv-entrypoint-name=main"
    # Direct3D's clip space has its y axis up, so the point lies at the other side of Vulkan's.
    for profile, options in {
        "vs": (),
        "gs": (main, "-fvk-invert-y"),
        "ps": (main,),
    }.items():
        entry = f"{profile.upper()}Main"
        run(
            "dxc",
            "-spirv",
            "-T",
            f"{profile}_6_2",
            "-E",
            entry,
            *options,
            hlsl,
            "-Fo",
            tmp_path / profile,
        )
    (tmp_path / "point.vert").write_text("""#version 450
layout(location = 0) out vec2 tint;
void main() { gl_Position = vec4(0.5, -0.25, 0.25, 2.0); gl_PointSize = 3.0; tint = vec2(7, 9); }
""")
    (tmp_path / "point.frag").write_text("""#version 450
layout(location = 0) in vec2 tint;
layout(location = 0) out vec4 c;
void main() { c = vec4(gl_PointCoord, tint); }
""")
    for stage in ("vert", "frag"):
        run(
            "glslangValidator",
            "-V",
            tmp_path / f"point.{stage}",
            "-o",
            tmp_path / stage,
        )
    runner = env["CROSSTL_CONFORMANCE_VKRUN"]
    images = [tmp_path / name for name in ("sprite.bin", "point.bin")]
    run(
        runner,
        "--capture-point-size",
        tmp_path / "vs",
        tmp_path / "ps",
        "VSMain",
        images[0],
        tmp_path / "gs",
    )
    run(runner, "--draw-point", tmp_path / "vert", tmp_path / "frag", "main", images[1])
    # The first command draws the two rows in the middle of the image.
    drawn, expected = (
        list(struct.iter_unpack("<4f", path.read_bytes()))[4:12] for path in images
    )
    assert sum(pixel[2:] == (7, 9) for pixel in expected) == 6
    assert drawn == [pytest.approx(pixel, abs=1e-6) for pixel in expected]
