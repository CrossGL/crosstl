"""CrossGL tessellation evaluation stages and Metal post-tessellation vertex functions, in both directions.

Metal has no domain stage: a ``[[patch(triangle|quad, N)]] vertex`` function reads its control points through a
``patch_control_point<T>`` member of its ``[[stage_in]]`` structure, the per-patch values through the other members,
and the position in the patch through ``[[position_in_patch]]`` (MSL 4.1 sections 5.1.5 and 5.2.3.2). The Metal
generator refused every tessellation evaluation stage, and the Metal importer kept ``patch_control_point`` and
``@patch`` verbatim and refused a subscript of the control points.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.metal_post_tessellation import (
    MetalPostTessellationError,
)
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser

TRIANGLE = """
shader Probe {
    struct ControlPoint {
        vec4 position @ POSITION;
        vec2 uv @ TEXCOORD0;
    }
    struct PatchConstants {
        float edges[3] @ SV_TessFactor;
        float inside @ SV_InsideTessFactor;
        vec4 extra @ EXTRA;
    }
    struct DomainOutput {
        vec4 position @ SV_Position;
        vec2 uv @ TEXCOORD0;
    }
    vec4 blend(OutputPatch<ControlPoint, 3> points, vec3 w) {
        return points[0].position * w.x + points[1].position * w.y + points[2].position * w.z;
    }
    tessellation_evaluation {
        DomainOutput main(PatchConstants constants, vec3 coord @ SV_DomainLocation,
                          OutputPatch<ControlPoint, 3> patch, uint id @ SV_PrimitiveID) @domain(tri) {
            DomainOutput output;
            output.position = blend(patch, coord) + constants.extra * float(id);
            output.uv = patch[0].uv * coord.x + patch[2].uv * coord.z;
            return output;
        }
    }
    fragment {
        vec4 main(DomainOutput input) @ gl_FragColor {
            return vec4(input.uv, 0.0, 1.0);
        }
    }
}
"""

QUAD = """
shader Probe {
    struct ControlPoint {
        vec4 position @ POSITION;
    }
    struct PatchConstants {
        float edges[4] @ SV_TessFactor;
        float inside[2] @ SV_InsideTessFactor;
    }
    struct DomainOutput {
        vec4 position @ SV_Position;
    }
    tessellation_evaluation {
        DomainOutput main(PatchConstants constants, vec2 coord @ SV_DomainLocation,
                          OutputPatch<ControlPoint, 4> patch) @domain(quad) @partitioning(integer) {
            DomainOutput output;
            output.position = patch[0].position * coord.x + patch[3].position * coord.y;
            return output;
        }
    }
}
"""

METAL = textwrap.dedent("""\
    #include <metal_stdlib>
    using namespace metal;

    struct ControlPoint {
        float4 position [[attribute(2)]];
        float2 uv [[attribute(5)]];
    };

    struct Patch {
        patch_control_point<ControlPoint> points;
        float4 extra [[attribute(0)]];
    };

    [[patch(quad, 4)]]
    vertex float4 probe(Patch patch [[stage_in]], float2 coord [[position_in_patch]], uint id [[patch_id]]) {
        float4 sum = 0.0;
        for (uint i = 0; i < patch.points.size(); ++i) {
            sum += patch.points[i].position * patch.points[i].uv.x;
        }
        return sum * coord.x + patch.extra * coord.y + float(id);
    }
    """)


def parse(code):
    return Parser(Lexer(code).get_tokens()).parse()


def compile_metal(tmp_path, source):
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun is not installed")
    (tmp_path / "patch.metal").write_text(source)
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", "patch.metal", "-o", "patch.air"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 and "unable to find utility" in result.stderr:
        pytest.skip("the Metal compiler is not installed")
    assert result.returncode == 0, result.stderr


def test_triangle_domain_becomes_a_patch_vertex_function(tmp_path):
    code = MetalCodeGen().generate(parse(TRIANGLE))

    assert (
        "[[patch(triangle, 3)]]\nvertex DomainOutput tessellation_evaluation_main("
        in code
    )
    assert (
        "patch_control_point<tessellation_evaluation_main_PatchPoint> points;" in code
    )
    assert "float4 position [[attribute(0)]];" in code
    assert "float2 uv [[attribute(1)]];" in code
    # Patch constants continue after the control points; the tessellation factors are not stage inputs.
    assert "float4 extra [[attribute(2)]];" in code
    assert "edges [[" not in code and "inside [[" not in code
    assert "float3 coord [[position_in_patch]]" in code
    assert "uint id [[patch_id]]" in code
    assert "ControlPoint patch[3];" in code
    assert "constants.extra = _crossglPatch.extra;" in code
    # A helper that takes the patch takes an array of its control points.
    assert "OutputPatch" not in code
    assert "float2 uv [[user(TEXCOORD0)]];" in code
    compile_metal(tmp_path, code)


def test_quad_domain_drops_the_host_set_partitioning(tmp_path):
    code = MetalCodeGen().generate(parse(QUAD))

    assert "[[patch(quad, 4)]]" in code
    assert "float2 coord [[position_in_patch]]" in code
    assert "partitioning" not in code
    # The body never names its patch constants, so no copy of them is made.
    assert "PatchConstants constants;" not in code
    compile_metal(tmp_path, code)


@pytest.mark.parametrize(
    "body",
    [
        "output.position = patch[0].position * constants.edges[0];",
        "output.position = use(constants);",
    ],
)
def test_the_tessellation_factors_come_from_the_tessellators_buffer(tmp_path, body):
    source = QUAD.replace(
        "output.position = patch[0].position * coord.x + patch[3].position * coord.y;",
        body,
    ).replace(
        "    tessellation_evaluation {",
        "    vec4 use(PatchConstants c) { return vec4(c.edges[0]); }\n    tessellation_evaluation {",
    )
    code = MetalCodeGen().generate(parse(source))
    flat = " ".join(code.split())
    assert (
        "device MTLQuadTessellationFactorsHalf* main_tessellation_factors [[buffer(0)]]"
        in flat
    )
    assert "uint _crossglPatchId [[patch_id]]" in flat
    for member, index, level in (
        ("edges", 3, "edgeTessellationFactor"),
        ("inside", 1, "insideTessellationFactor"),
    ):
        assert (
            f"constants.{member}[{index}] = float(main_tessellation_factors[_crossglPatchId].{level}[{index}]);"
            in flat
        ), code
    compile_metal(tmp_path, code)


def test_isoline_domain_is_refused():
    source = QUAD.replace("@domain(quad)", "@domain(isoline)")
    with pytest.raises(MetalPostTessellationError, match="triangle and quad"):
        MetalCodeGen().generate(parse(source))


def test_metal_patch_function_imports_as_a_tessellation_evaluation_stage(tmp_path):
    path = tmp_path / "patch.metal"
    path.write_text(METAL)
    crossgl = crosstl.translate(str(path), backend="cgl")

    assert "tessellation_evaluation {" in crossgl
    assert "patch_control_point" not in crossgl
    # The HLSL importer's spelling: the domain before the entry, the position in the patch as gl_TessCoord, which
    # GLSL also reads, and the float4 result as the position (MSL 5.2.3.3), after the parameter list.
    assert (
        '@domain("quad")\n        vec4 probe(Patch patch, OutputPatch<ControlPoint, 4> patch_points, '
        "vec2 coord @gl_TessCoord, uint id @gl_PrimitiveID) @gl_Position {"
    ) in crossgl
    assert "SV_DomainLocation" not in crossgl
    assert "patch_points[i].position" in crossgl
    assert "i < 4;" in crossgl


TRIANGLE_POINTS_ONLY = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct ControlPoint {
        float4 position [[attribute(0)]];
    };

    struct Patch {
        patch_control_point<ControlPoint> points;
    };

    [[patch(triangle, 3)]]
    vertex float4 probe(Patch patch [[stage_in]], float3 coord [[position_in_patch]]) {
        return patch.points[0].position * coord.x + patch.points[1].position * coord.y
            + patch.points[2].position * coord.z;
    }
    """)


def test_metal_patch_function_without_patch_constants_drops_the_empty_structure(
    tmp_path,
):
    path = tmp_path / "patch.metal"
    path.write_text(TRIANGLE_POINTS_ONLY)
    crossgl = crosstl.translate(str(path), backend="cgl")

    assert "struct Patch" not in crossgl
    assert (
        '@domain("tri")\n        vec4 probe(OutputPatch<ControlPoint, 3> patch_points, '
        "vec3 coord @gl_TessCoord) @gl_Position {"
    ) in crossgl
    hlsl = crosstl.translate(str(path), backend="directx")
    assert '[domain("tri")]' in hlsl
    assert "SV_DomainLocation" in hlsl
    assert "struct Patch" not in hlsl
    code = crosstl.translate(str(path), backend="metal")
    assert "[[patch(triangle, 3)]]" in code
    compile_metal(tmp_path, code)


HLSL_DOMAIN = textwrap.dedent("""
    struct ControlPoint { float4 position : POSITION; };
    struct PatchConstants {
        float edges[3] : SV_TessFactor;
        float inside : SV_InsideTessFactor;
        float4 extra : EXTRA;
    };
    struct DomainOutput { float4 position : SV_Position; };

    [domain("tri")]
    DomainOutput main(PatchConstants constants, float3 coord : SV_DomainLocation,
                      const OutputPatch<ControlPoint, 3> patch) {
        DomainOutput output;
        output.position = patch[0].position * coord.x + patch[1].position * coord.y
            + patch[2].position * coord.z + constants.extra;
        return output;
    }
    """)


def test_hlsl_domain_shader_translates_to_a_patch_vertex_function(tmp_path):
    # The HLSL importer names the tessellation factors gl_TessLevelOuter and gl_TessLevelInner; they stay out of
    # the stage input as SV_TessFactor and SV_InsideTessFactor do.
    path = tmp_path / "domain.hlsl"
    path.write_text(HLSL_DOMAIN)
    code = crosstl.translate(str(path), backend="metal")

    assert "[[patch(triangle, 3)]]" in code
    assert "float4 position [[attribute(0)]];" in code
    assert "float4 extra [[attribute(1)]];" in code
    assert "edges [[" not in code and "inside [[" not in code
    assert "float3 coord [[position_in_patch]]" in code
    compile_metal(tmp_path, code)


def test_metal_patch_function_round_trip_keeps_attribute_indices(tmp_path):
    path = tmp_path / "patch.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="metal")

    assert "[[patch(quad, 4)]]" in code
    assert "float4 position [[attribute(2)]];" in code
    assert "float2 uv [[attribute(5)]];" in code
    assert "float4 extra [[attribute(0)]];" in code
    compile_metal(tmp_path, code)


def test_metal_patch_function_translates_to_hlsl_domain_shader(tmp_path):
    path = tmp_path / "patch.metal"
    path.write_text(METAL)
    hlsl = crosstl.translate(str(path), backend="directx")

    assert '[domain("quad")]' in hlsl
    assert "OutputPatch<ControlPoint, 4>" in hlsl
    assert "SV_DomainLocation" in hlsl


UNREAD = """#include <metal_stdlib>
using namespace metal;
struct Corner { float4 position [[position]]; float height; };
[[patch(quad, 4)]] vertex Corner terrain(float2 uv [[position_in_patch]], uint id [[patch_id]],
                                         constant float2* corners [[buffer(0)]]) {
    Corner corner;
    corner.position = float4(corners[id] + uv, 0.0, 1.0);
    corner.height = uv.x;
    return corner;
}
"""


def test_a_patch_function_that_reads_no_control_points_keeps_their_number(tmp_path):
    # Direct3D compares the numbers of control points of the hull and domain shaders when it creates the pipeline.
    path = tmp_path / "terrain.metal"
    path.write_text(UNREAD)
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "struct UnreadControlPoint {\n};" in hlsl
    assert "const OutputPatch<UnreadControlPoint, 4> unread_patch" in hlsl
    slang = crosstl.translate(str(path), backend="slang", format_output=False)
    assert "const OutputPatch<UnreadControlPoint, 4> unread_patch" in slang
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "[[patch(quad, 4)]]" in metal and "UnreadControlPoint" not in metal
    if shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(hlsl)
        command = ["dxc", "-T", "ds_6_0", "-E", "DSMain", "out.hlsl"]
        ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
        assert "InputControlPointCount=4" in ran.stdout
    if shutil.which("slangc"):
        (tmp_path / "out.slang").write_text(slang)
        command = ["slangc", "-target", "spirv-asm", "-stage", "domain"]
        command += ["-entry", "terrain", "out.slang"]
        ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
