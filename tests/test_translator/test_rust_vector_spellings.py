"""Rust output reads HLSL's vector names (``float3``) as GLSL's (``vec3``).

CrossGL accepts both, and the SPIR-V importer writes HLSL's. The rust-gpu output compared types by name in places: it
refused a ``float4 gl_Position`` because rust-gpu delivers a ``vec4``, and did not store a ``float3`` buffer element
in the 16 bytes std430 gives it, as it does a ``vec3`` one.
"""

import re

import pytest

import crosstl
from tools.coverage import execution, lowering

NAMES = {
    "vec2": "float2",
    "vec3": "float3",
    "vec4": "float4",
    "ivec3": "int3",
    "uvec3": "uint3",
    "bvec2": "bool2",
}

COMPUTE = """shader Probe {
    struct Item { ivec3 cell; float weight; vec4 colour; };
    vec3 scaled(vec3 v, inout vec2 acc) { acc += v.xy; return v * 2.0; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<vec3> outp @binding(0);
        RWStructuredBuffer<Item> items @binding(1);
        void main() {
            uvec3 id = gl_GlobalInvocationID;
            vec2 acc = vec2(0.0);
            outp[id.x] = scaled(outp[id.x + 1u], acc);
            bvec2 above = greaterThan(acc, vec2(1.0));
            items[id.x].cell = ivec3(id) + (above.x ? 1 : 0);
            items[id.x].colour = vec4(outp[id.x], acc.x);
        }
    }
}
"""

VERTEX = """shader Probe {
    struct VSOutput { vec4 position @gl_Position; vec2 uv @TEXCOORD0; };
    vertex {
        VSOutput main(vec3 position @POSITION, uint index @gl_VertexIndex) {
            VSOutput result;
            result.position = vec4(position, 1.0);
            result.uv = position.xy * float(index);
            return result;
        }
    }
}
"""


def _rust(tmp_path, source):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="rust", format_output=False)


def _hlsl_names(source):
    """``source`` with every declared vector type, but not the constructors, in HLSL's spelling."""
    return re.sub(r"\b[iub]?vec[234]\b(?!\()", lambda name: NAMES[name[0]], source)


@pytest.mark.parametrize("source", [COMPUTE, VERTEX], ids=["compute", "vertex"])
def test_both_spellings_give_the_same_rust(tmp_path, source):
    renamed = _hlsl_names(source)
    assert renamed != source
    assert _rust(tmp_path, renamed) == _rust(tmp_path, source)


def test_a_buffer_of_float3_has_std430s_stride(tmp_path):
    code = _rust(tmp_path, _hlsl_names(COMPUTE))
    assert "outp: &mut [Vec4]" in code
    if not lowering.can_lower("rust"):
        pytest.skip("rust-gpu is not installed")
    assert "ArrayStride 16" in execution.as_spirv("rust", code)
