"""A domain shader in a file without its hull states the hull's spacing and winding itself or through source options.

GLSL declares both on the evaluation shader. See :mod:`crosstl.backend.DirectX.domain_modes`.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import DirectXSourceRefusal
from crosstl.translator.semantics.tessellation_patches import (
    TessellationPatchUnsupportedError,
)

COMMON = """struct Point { float4 pos : SV_Position; float3 normal : NORMAL0; };
struct Patch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
"""
HULL = """Patch Levels(InputPatch<Point, 3> patch) {
    Patch o;
    o.edges[0] = o.edges[1] = o.edges[2] = 3.0;
    o.inside = 3.0;
    return o;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_ccw")]
[outputcontrolpoints(3)]
[patchconstantfunc("Levels")]
Point HSMain(InputPatch<Point, 3> patch, uint id : SV_OutputControlPointID) { return patch[id]; }
"""
DOMAIN = """[domain("tri")]
Point DSMain(Patch factors, float3 uvw : SV_DomainLocation, const OutputPatch<Point, 3> patch) {
    Point o;
    o.pos = patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z;
    o.normal = patch[0].normal;
    return o;
}
"""
MODES = {
    "domain_partitioning": "fractional_odd",
    "domain_output_topology": "triangle_cw",
}


def _translate(tmp_path, source, backend="opengl", **options):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=backend, format_output=False, source_options=options
    )


def _compile(tmp_path, code):
    if shutil.which("glslangValidator") is None:
        return
    artifact = tmp_path / "out.tese"
    artifact.write_text(code)
    result = subprocess.run(
        ["glslangValidator", str(artifact)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout


def test_options_state_the_hulls_modes(tmp_path):
    code = _translate(tmp_path, COMMON + DOMAIN, **MODES)
    assert "layout(triangles, fractional_odd_spacing, cw) in;" in code
    _compile(tmp_path, code)


def test_the_entry_point_states_the_hulls_modes(tmp_path):
    stated = DOMAIN.replace(
        '[domain("tri")]',
        '[domain("tri")]\n[partitioning("fractional_even")]\n[outputtopology("triangle_ccw")]',
    )
    code = _translate(tmp_path, COMMON + stated)
    assert "layout(triangles, fractional_even_spacing, ccw) in;" in code
    # What the source states wins over the options.
    assert _translate(tmp_path, COMMON + stated, **MODES) == code


def test_a_hull_in_the_file_wins_over_the_options(tmp_path):
    source = COMMON + HULL + DOMAIN
    assert _translate(tmp_path, source, "cgl", **MODES) == _translate(
        tmp_path, source, "cgl"
    )
    assert "equal_spacing, ccw) in;" in _translate(tmp_path, source, **MODES)


@pytest.mark.parametrize("option", sorted(MODES))
def test_the_refusal_names_the_missing_option(tmp_path, option):
    others = {name: value for name, value in MODES.items() if name != option}
    with pytest.raises(TessellationPatchUnsupportedError, match=option) as error:
        _translate(tmp_path, COMMON + DOMAIN, **others)
    assert error.value.reason_code == "domain-without-hull"


@pytest.mark.parametrize("option", sorted(MODES))
def test_an_unknown_mode_is_refused(tmp_path, option):
    with pytest.raises(DirectXSourceRefusal, match=option):
        _translate(tmp_path, COMMON + DOMAIN, **{option: "triangles"})


def test_a_program_without_a_domain_shader_ignores_the_options(tmp_path):
    source = "float4 main(float2 uv : TEXCOORD0) : SV_Target { return uv.xyxy; }\n"
    assert _translate(tmp_path, source, **MODES) == _translate(tmp_path, source)
