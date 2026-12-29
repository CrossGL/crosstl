"""Fragment inputs that a shader interpolates itself, also through its functions."""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.semantics.interpolated_inputs import InterpolatedValueError
from tools.coverage import validators

GLSL = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 n;
layout(location = 2) noperspective in float w;
layout(location = 3) centroid in vec2 c;
layout(location = 4) flat in vec2 k;
layout(location = 5) sample in vec4 weights[2];
layout(location = 0) out vec4 color;
void main() {
  color = vec4(interpolateAtSample(uv, 3) + interpolateAtOffset(uv, vec2(0.25, -0.25)),
               interpolateAtCentroid(w) + interpolateAtCentroid(k).y, uv.x + n.z)
        + interpolateAtSample(c, 1).xyxy + interpolateAtOffset(weights[1], uv.x > 0.0 ? vec2(0.1) : vec2(0.2));
}
"""

# A function reads the input by its name, and calls another one that interpolates it.
GLSL_FUNCTIONS = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 weights[3];
layout(location = 0) out vec4 color;
vec4 deep(vec2 o) { return interpolateAtOffset(weights[1], o) + weights[2]; }
vec4 at(int s, bool b) { return deep(b ? vec2(0.1) : uv) + interpolateAtSample(uv.y, s); }
void main() { color = at(0, true) + at(1, uv.x > 0.0); }
"""

# HLSL's functions interpolate their own parameters, and locals.
HLSL_FUNCTIONS = """
struct V { float4 p : SV_Position; float2 uv : TEXCOORD0; noperspective float3 n : NORMAL; };
float2 at(float2 value, uint s) { return EvaluateAttributeAtSample(value, s) + value; }
float2 both(V v) { V same = v; return at(v.uv, 0) + at(same.n.xy, 1) + EvaluateAttributeCentroid(v.n).xy; }
float4 PSMain(V v) : SV_Target {
  float2 copy = v.uv;
  return float4(both(v), EvaluateAttributeSnapped(copy, int2(3, -4)));
}
"""

HLSL_NESTED = """
struct In { float2 uv : TEXCOORD0; noperspective float3 n : NORMAL; };
struct V { float4 p : SV_Position; In data; float4 c : COLOR; };
float2 at(In v, uint s) { return EvaluateAttributeAtSample(v.uv, s) + v.uv; }
float2 deep(V v) { return at(v.data, 1) + EvaluateAttributeSnapped(v.data.n, int2(1, 1)).xy; }
float4 PSMain(V v) : SV_Target { return float4(at(v.data, 0) + deep(v), 0, 0) + EvaluateAttributeCentroid(v.c); }
"""

HLSL_LOOSE = """
float2 at(float2 uv, uint s) { return EvaluateAttributeAtSample(uv, s) + uv; }
float4 PSMain(float2 uv : TEXCOORD0, noperspective float2 k : TEXCOORD1) : SV_Target {
  return float4(at(uv, 0) + at(k, 1), EvaluateAttributeCentroid(k));
}
"""

# GLSL joins inputs without a location by their names, which a parameter and a local of a function have too.
CGL_NAMES = """
shader m {
  struct F { vec2 uv @user(a); float d @user(e); };
  vec2 at(vec2 uv, int s) { vec2 d = uv * 2.0; return interpolateAtSample(uv, s) + d; }
  fragment {
    vec4 main(F i) @gl_FragColor { vec2 d = at(i.uv, 1) + i.d; vec2 uv = d * d; return vec4(at(i.uv, 2) + d, uv); }
  }
}
"""

BLOCK = """#version 450
in Data { layout(location = 1) centroid vec2 uv; layout(location = 2) noperspective vec3 n[2]; } data;
layout(location = 5) in vec4 w;
layout(location = 0) out vec4 color;
vec4 deep(vec2 o) { return w * o.x + data.n[0].xyzx + interpolateAtOffset(data.uv, o).xyxy; }
void main() { color = deep(data.uv) + interpolateAtCentroid(data.n[1]).xyzz; }
"""

PROGRAMS = {
    "glsl": (GLSL, ".frag"),
    "glsl-functions": (GLSL_FUNCTIONS, ".frag"),
    "hlsl-functions": (HLSL_FUNCTIONS, ".hlsl"),
    "hlsl-nested": (HLSL_NESTED, ".hlsl"),
    "hlsl-loose": (HLSL_LOOSE, ".hlsl"),
    "names": (CGL_NAMES, ".cgl"),
    "block": (BLOCK, ".frag"),
}


def _translated(tmp_path, source, suffix, target):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _flat(code):
    return re.sub(r"\s*([&*])\s*", r"\1", re.sub(r"\s+", " ", code))


def _valid(language, code):
    if not validators.available(language):
        pytest.skip(f"no validator for {language}")
    result = validators.validate(language, code, "fragment")
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize(
    "target, language", [("opengl", "glsl"), ("vulkan", "spirv"), ("directx", "hlsl")]
)
@pytest.mark.parametrize("program", PROGRAMS)
def test_every_target_interpolates_the_input_itself(
    tmp_path, program, target, language
):
    _valid(language, _translated(tmp_path, *PROGRAMS[program], target))


@pytest.mark.parametrize("program", PROGRAMS)
def test_metal_interpolates_members_of_the_stage_input(tmp_path, program):
    source, suffix = PROGRAMS[program]
    code = _flat(_translated(tmp_path, source, suffix, "metal"))
    assert "interpolateAt" not in code and "cgl_pull" not in code
    # Each interpolation is a method of a member that the structure of the stage input declares so.
    names = set(re.findall(r"\.(\w+)\s*\.interpolate_at_\w+\(", code))
    assert names
    for name in names:
        assert re.search(
            rf"interpolant<float\d?, interpolation::(no_)?perspective> {name}\b", code
        )


def test_metal_reads_the_other_uses_where_the_input_says(tmp_path):
    code = _flat(_translated(tmp_path, GLSL, ".frag", "metal"))
    for declaration in (
        "interpolant<float2, interpolation::perspective> uv [[user(locn0)]];",
        "float3 n [[user(locn1)]];",
        "interpolant<float, interpolation::no_perspective> w [[user(locn2)]];",
        "interpolant<float2, interpolation::perspective> c [[user(locn3)]];",
        "float2 k [[user(locn4)]] [[flat]];",
        "interpolant<float4, interpolation::perspective> weights_0 [[user(locn5)]];",
        "interpolant<float4, interpolation::perspective> weights_1 [[user(locn6)]];",
        "uint sample_index [[sample_id]]",
    ):
        assert declaration in code
    for read in (
        "input.uv = input_pulled.uv.interpolate_at_center();",
        "input.n = input_pulled.n;",
        "input.c = input_pulled.c.interpolate_at_centroid();",
        "input.weights[1] = input_pulled.weights_1.interpolate_at_sample(sample_index);",
        "input_pulled.uv.interpolate_at_sample(3)",
        # Metal counts an offset from the corner of the pixel.
        "input_pulled.uv.interpolate_at_offset(float2(0.25, -0.25) + 0.5)",
        "(input.uv.x > 0.0 ? float2(0.1) : float2(0.2)) + 0.5)",
        "input_pulled.w.interpolate_at_centroid() + input.k.y",
    ):
        assert read in code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx"])
@pytest.mark.parametrize("program", PROGRAMS)
def test_metal_output_is_read_back(tmp_path, program, target):
    metal = _translated(tmp_path, *PROGRAMS[program], "metal")
    code = _translated(tmp_path, metal, ".metal", target)
    _valid({"opengl": "glsl", "vulkan": "spirv", "directx": "hlsl"}[target], code)


def test_a_function_is_copied_for_each_input(tmp_path):
    code = _flat(_translated(tmp_path, HLSL_LOOSE, ".hlsl", "opengl"))
    assert "interpolateAtSample(uv_input, int(s))" in code
    assert "interpolateAtSample(k_input, int(s))" in code
    assert "vec2 at(" not in code


def test_hlsl_reads_a_flat_input(tmp_path):
    source = """#version 450
layout(location = 0) flat in vec4 k;
layout(location = 0) out vec4 color;
void main() { color = interpolateAtCentroid(k); }
"""
    code = _translated(tmp_path, source, ".frag", "directx")
    assert "EvaluateAttribute" not in code
    _valid("hlsl", code)


@pytest.mark.parametrize("target", ["metal", "opengl", "vulkan"])
def test_a_value_that_is_no_input_is_refused(tmp_path, target):
    source = """
float4 PSMain(float2 uv : TEXCOORD0) : SV_Target { uv *= 2.0; return EvaluateAttributeCentroid(uv).xyxy; }
"""
    with pytest.raises(InterpolatedValueError, match="the shader writes"):
        _translated(tmp_path, source, ".hlsl", target)


def test_metal_refuses_a_computed_index(tmp_path):
    source = GLSL_FUNCTIONS.replace("weights[1]", "weights[int(o.x)]")
    with pytest.raises(InterpolatedValueError, match="not a constant"):
        _translated(tmp_path, source, ".frag", "metal")
    _valid("glsl", _translated(tmp_path, source, ".frag", "opengl"))
    _valid("spirv", _translated(tmp_path, source, ".frag", "vulkan"))


def test_metal_joins_the_members_of_a_block_by_their_locations(tmp_path):
    vertex = """#version 450
out Data { layout(location = 1) centroid vec2 uv; layout(location = 2) noperspective vec3 n[2]; } data;
layout(location = 5) out vec4 w;
void main() { gl_Position = w = vec4(gl_VertexID); data.uv = vec2(1); data.n[0] = data.n[1] = vec3(2); }
"""
    fragment = BLOCK.replace(" + interpolateAtOffset(data.uv, o).xyxy", "").replace(
        "interpolateAtCentroid(data.n[1])", "data.n[1]"
    )
    members = [
        "float2 uv [[user(locn1)]] [[centroid_perspective]];",
        "float3 n_0 [[user(locn2)]] [[center_no_perspective]];",
        "float3 n_1 [[user(locn3)]] [[center_no_perspective]];",
        "float4 w [[user(locn5)]];",
    ]
    for source, suffix in ((vertex, ".vert"), (fragment, ".frag")):
        code = _flat(_translated(tmp_path, source, suffix, "metal"))
        assert all(member in code for member in members)
    # A function that reads the inputs by name gets the structure that they are copied into.
    assert "deep(float2 o, FragmentInput input)" in code
    assert "deep(input.data.uv, input)" in code
