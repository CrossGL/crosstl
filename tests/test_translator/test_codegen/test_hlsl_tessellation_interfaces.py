"""Hull and domain entry interfaces in the generated HLSL.

A domain entry's ``float4`` value result is the clip-space position.

A Metal post-tessellation vertex function returns its position as a plain ``float4`` (MSL 5.2.3.3), and the Metal
importer writes it as a CrossGL ``tessellation_evaluation`` entry whose ``vec4`` result has no semantic, just as a
vertex entry's ``vec4`` result is ``gl_Position`` (GLSL 4.60 section 7.1). The HLSL generator gave vertex entries
``SV_POSITION`` but left the domain entry's result bare, which DXC rejects ("Semantic must be defined for all outputs
of an entry function or patch constant function").

The structures hull and domain entries pass between stages (``InputPatch``/``OutputPatch`` elements, the
patch-constant data and the results) give a member that has only a ``@location(N)`` the semantic ``TEXCOORD<N>``, as
vertex outputs and pixel inputs do. Each such member used to keep the bare semantic ``location``, so members at
different locations linked as one.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

CROSSGL_SOURCE = """
shader DomainPosition {
    struct ControlPoint {
        vec4 position @location(0);
    }
    struct Patch {
        vec4 extra @location(1);
    }
    tessellation_evaluation {
        @ stage_entry
        @domain("tri")
        vec4 probe(Patch patch, OutputPatch<ControlPoint, 3> points, vec3 coord @gl_TessCoord) {
            return points[0].position * coord.x + patch.extra * coord.y;
        }
    }
}
"""

HULL_SOURCE = """shader HullVaryings {
    struct ControlPoint {
        vec4 position @location(0);
        vec2 uv @location(1);
    }
    struct PatchData {
        vec3 edges @ SV_TessFactor;
        float inside @ SV_InsideTessFactor;
        vec4 tint @location(2);
    }
    tessellation_control {
        PatchData HSConst(InputPatch<ControlPoint, 3> patch) {
            PatchData data;
            data.edges[0] = 1.0;
            data.edges[1] = 1.0;
            data.edges[2] = 1.0;
            data.inside = 1.0;
            data.tint = patch[0].position;
            return data;
        }

        ControlPoint main(InputPatch<ControlPoint, 3> patch, uint id @ SV_OutputControlPointID)
            @domain(tri)
            @partitioning(integer)
            @outputtopology(triangle_cw)
            @outputcontrolpoints(3)
            @patchconstantfunc(HSConst) {
            return patch[id];
        }
    }
}
"""

DOMAIN_SOURCE = """shader DomainVaryings {
    struct ControlPoint {
        vec4 position @location(0);
        vec2 uv @location(1);
    }
    struct PatchData {
        vec3 edges @ SV_TessFactor;
        float inside @ SV_InsideTessFactor;
        vec4 tint @location(2);
    }
    tessellation_evaluation {
        vec4 main(PatchData data, OutputPatch<ControlPoint, 3> patch, vec3 bary @ SV_DomainLocation)
            @domain(tri) {
            return patch[0].position * bary.x + data.tint * bary.y + vec4(patch[1].uv, 0.0, 0.0) * bary.z;
        }
    }
}
"""

METAL_SOURCE = """
#include <metal_stdlib>
using namespace metal;

struct ControlPoint {
    float4 position [[attribute(0)]];
};

struct Patch {
    patch_control_point<ControlPoint> points;
    float4 extra [[attribute(1)]];
};

[[patch(quad, 4)]]
vertex float4 surface(Patch patch [[stage_in]], float2 uv [[position_in_patch]]) {
    return patch.points[0].position * uv.x + patch.extra * uv.y;
}
"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_domain_vec4_result_is_the_position(tmp_path):
    code = _translate(tmp_path, "domain.cgl", CROSSGL_SOURCE)
    assert re.search(r"float3 coord : SV_DomainLocation\)\s*:\s*SV_POSITION", code)


def test_metal_post_tessellation_vertex_result_is_the_position(tmp_path):
    code = _translate(tmp_path, "surface.metal", METAL_SOURCE)
    assert '[domain("quad")]' in code
    assert re.search(r"float2 uv : SV_DomainLocation\)\s*:\s*SV_POSITION", code)


@pytest.mark.parametrize("source", [HULL_SOURCE, DOMAIN_SOURCE], ids=["hull", "domain"])
def test_location_members_of_patch_structures_take_texcoord(tmp_path, source):
    code = _translate(tmp_path, "patch.cgl", source)
    assert re.search(r"float4 position\s*:\s*TEXCOORD0;", code)
    assert re.search(r"float2 uv\s*:\s*TEXCOORD1;", code)
    assert re.search(r"float4 tint\s*:\s*TEXCOORD2;", code)
    assert re.search(r"float edges\[3\]\s*:\s*SV_TessFactor;", code)
    assert "location;" not in code


def test_metal_patch_attributes_take_texcoord(tmp_path):
    code = _translate(tmp_path, "surface.metal", METAL_SOURCE)
    assert re.search(r"float4 position\s*:\s*TEXCOORD0;", code)
    assert re.search(r"float4 extra\s*:\s*TEXCOORD1;", code)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize(
    ("name", "source", "profile", "entry"),
    [
        ("domain.cgl", CROSSGL_SOURCE, "ds_6_0", "DSMain"),
        ("surface.metal", METAL_SOURCE, "ds_6_0", "DSMain"),
        ("hull.cgl", HULL_SOURCE, "hs_6_0", "HSMain"),
        ("patch_domain.cgl", DOMAIN_SOURCE, "ds_6_0", "DSMain"),
    ],
    ids=["crossgl-domain", "metal-domain", "hull-varyings", "domain-varyings"],
)
def test_dxc_compiles_the_tessellation_entry(tmp_path, name, source, profile, entry):
    shader = tmp_path / "tessellation.hlsl"
    shader.write_text(_translate(tmp_path, name, source), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", profile, "-E", entry, str(shader)]
    command += ["-Fo", str(tmp_path / "tessellation.dxil")]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
