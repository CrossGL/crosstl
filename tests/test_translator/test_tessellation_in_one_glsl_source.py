"""Tessellation stages and their neighbours in one GLSL source, whose varyings have semantics without a location.

Each stage is a section of the source behind its own macro, so OpenGL and SPIR-V link the sections by the locations of
:func:`crosstl.translator.semantics.linked_varyings.locate_tessellation_varyings`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_linked_varyings import TESSELLATION, _draw

GUARDS = {
    "vert": "GL_VERTEX_SHADER",
    "tesc": "GL_TESS_CONTROL_SHADER",
    "tese": "GL_TESS_EVALUATION_SHADER",
    "geom": "GL_GEOMETRY_SHADER",
    "frag": "GL_FRAGMENT_SHADER",
}
ENTRIES = {"vert": "VSMain", "tesc": "HSMain", "tese": "DSMain", "frag": "PSMain"}
PIXEL = "float4 PSMain(Varyings i) : SV_Target { return float4(i.uv, i.h, i.w.x); }"
LOOSE_PIXEL = """float4 PSMain(float4 p : SV_Position, float h : HEIGHT, float3 place : WORLDPOS, float2 at : TEXCOORD0)
    : SV_Target { return float4(at, h, place.x); }"""
GEOMETRY = """
struct Emitted { float4 p : SV_Position; float h : HEIGHT; float2 uv : TEXCOORD0; float3 w : WORLDPOS; };
[maxvertexcount(3)]
void GSMain(triangle Varyings i[3], inout TriangleStream<Emitted> s) {
    for (uint k = 0; k < 3; k++) {
        Emitted o;
        o.p = i[k].p;
        o.h = i[k].h;
        o.uv = i[k].uv;
        o.w = i[k].w;
        s.Append(o);
    }
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
struct Varyings { float4 position [[position]]; float3 world; float2 uv; };
[[patch(quad, 4)]] vertex Varyings terrain(uint id [[patch_id]], float2 uv [[position_in_patch]]) {
    Varyings out;
    out.position = float4(uv, id, 1);
    out.world = out.position.xyz;
    out.uv = uv;
    return out;
}
fragment float4 shade(Varyings in [[stage_in]]) { return float4(in.world, in.uv.x); }
"""


def _sections(code):
    """The source of each stage: the lines outside every guard and those behind the stage's own macro."""
    code = re.sub(
        r"#if defined\((\w+)\) \|\| defined\(GL_TESSELLATION_\w+\)", r"#ifdef \1", code
    )
    found = {}
    for stage, macro in GUARDS.items():
        if f"#ifdef {macro}\n" not in code:
            continue
        lines, keep, others = [], True, set(GUARDS.values()) - {macro}
        depth = 0
        for line in code.splitlines():
            directive = re.match(r"#\s*(if|ifdef|ifndef|endif)\b\s*(\w*)", line)
            if directive and directive[1] == "endif":
                if depth == 1 and not keep:
                    keep, depth = True, 0
                    continue
                depth -= 1
            elif directive:
                depth += 1
                if keep and directive[2] in others:
                    keep, depth = False, 1
                    continue
            if keep:
                lines.append(line.replace(f"#ifdef {macro}", "#if 1"))
        found[stage] = "\n".join(lines) + "\n"
    return found


def _translate(tmp_path, name, source, **options):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(
        str(path), backend="opengl", format_output=False, source_options=options
    )
    return _sections(code)


def _link(tmp_path, sections):
    if shutil.which("glslangValidator") is None:
        return
    files = []
    for stage, code in sections.items():
        files.append(str(tmp_path / f"stage.{stage}"))
        (tmp_path / f"stage.{stage}").write_text(code, encoding="utf-8")
    for arguments in (["-l"], ["-G", "-l", "-o", str(tmp_path / "linked.spv")]):
        result = subprocess.run(
            ["glslangValidator", *arguments, *files], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("pixel", [PIXEL, LOOSE_PIXEL])
def test_the_stages_of_a_hull_and_a_domain_shader_link(tmp_path, pixel):
    sections = _translate(tmp_path, "all.hlsl", TESSELLATION.replace(PIXEL, pixel))
    assert list(sections) == ["vert", "tesc", "tese", "frag"]
    _link(tmp_path, sections)
    values = _draw({ENTRIES[stage]: code for stage, code in sections.items()}, (1, 1))
    assert values == pytest.approx((-0.625, -0.625, 0.5625, -0.625))


def test_a_geometry_shader_after_the_domain_shader_links(tmp_path):
    source = TESSELLATION.replace("float4 PSMain", GEOMETRY + "float4 PSMain")
    sections = _translate(tmp_path, "all.hlsl", source)
    assert list(sections) == ["vert", "tesc", "tese", "geom", "frag"]
    _link(tmp_path, sections)
    shaders = {
        {**ENTRIES, "geom": "GSMain"}[stage]: code for stage, code in sections.items()
    }
    assert _draw(shaders, (1, 1)) == pytest.approx((-0.625, -0.625, 0.5625, -0.625))


def test_a_metal_patch_function_and_its_fragment_function_link(tmp_path):
    options = {
        "domain_partitioning": "integer",
        "domain_output_topology": "triangle_ccw",
    }
    sections = _translate(tmp_path, "patch.metal", METAL, **options)
    assert list(sections) == ["tese", "frag"]
    located = r"layout\(location = (\d+)\) %s (vec\d) \w*(world|uv);"
    outputs = re.findall(located % "out", sections["tese"])
    assert len(outputs) == 2
    assert outputs == re.findall(located % "in", sections["frag"])
    _link(tmp_path, sections)
