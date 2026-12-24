"""WGSL and Slang output bind every ``gl_`` built-in they read, or refuse it.

A CrossGL built-in read by name that the generator does not bind used to be copied into the output verbatim:
``var x: i32 = gl_BaseInstance;`` in WGSL and ``uint x = gl_IncomingRayFlagsEXT;`` in Slang are undeclared
identifiers that naga, Tint and slangc reject. WGSL has no base vertex, base instance, draw index, point coordinate,
sample position or NVIDIA SM built-ins, and Slang no sample position (``GetRenderTargetSamplePosition`` is HLSL-only)
or SM built-ins, so those reads are refused. Slang reads a hit or intersection stage's incoming ray flags and its
object/world matrices through ``RayFlags()``, ``ObjectToWorld3x4()``, ``ObjectToWorld4x3()``, ``WorldToObject3x4()``
and ``WorldToObject4x3()``: GLSL's ``mat4x3`` (four columns of three) is the 3x4 matrix the ``3x4`` intrinsics return,
and the ``3x4EXT`` spellings (``mat3x4``) are its transpose.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from crosstl.translator.refusals import WGSLRefusal
from tools.coverage import validators

# (buffer element type, the stored value of x) for each built-in type the probes read.
_STORE = {
    "float": ("float", "x"),
    "vec2": ("float", "x.x"),
    "int": ("uint", "uint(x)"),
    "uint": ("uint", "x"),
    "bool": ("uint", "x ? 1u : 0u"),
}


def _stage(stage, name, type_name):
    buffer_type, store = _STORE[type_name]
    body = f"""            {type_name} x = {name};
            outp[0] = {store};"""
    if stage == "compute":
        return f"""shader Probe {{
    compute {{
        buffer {buffer_type}* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
{body}
        }}
    }}
}}
"""
    if stage == "vertex":
        # WebGPU gives a vertex shader no writable storage, so the value goes to the position.
        return f"""shader Probe {{
    vertex {{
        vec4 main() @ gl_Position {{
            {type_name} x = {name};
            return vec4(float({store}));
        }}
    }}
}}
"""
    return f"""shader Probe {{
    {stage} {{
        buffer {buffer_type}* outp;
        vec4 main() @ gl_FragColor {{
{body}
            return vec4(0.0);
        }}
    }}
}}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize(
    "stage, name, type_name",
    [
        ("vertex", "gl_BaseInstance", "int"),
        ("vertex", "gl_BaseVertex", "int"),
        ("vertex", "gl_DrawID", "int"),
        ("fragment", "gl_PointCoord", "vec2"),
        ("fragment", "gl_SamplePosition", "vec2"),
        ("compute", "gl_SMIDNV", "uint"),
        ("compute", "gl_WarpIDNV", "uint"),
    ],
)
def test_wgsl_refuses_a_builtin_it_has_no_value_for(tmp_path, stage, name, type_name):
    with pytest.raises(WGSLRefusal, match=rf"built-in {name}\b"):
        _translate(tmp_path, _stage(stage, name, type_name), "wgsl")


def test_wgsl_refuses_an_unbound_builtin_read_in_a_helper(tmp_path):
    source = """shader Probe {
    uint sm() {
        return gl_SMIDNV;
    }
    compute {
        buffer uint* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            outp[0] = sm();
        }
    }
}
"""
    with pytest.raises(WGSLRefusal, match=r"built-in gl_SMIDNV\b"):
        _translate(tmp_path, source, "wgsl")


@pytest.mark.parametrize(
    "stage, name, type_name, builtin",
    [
        ("fragment", "gl_FrontFacing", "bool", "front_facing"),
        ("fragment", "gl_SampleID", "int", "sample_index"),
        ("vertex", "gl_VertexIndex", "int", "vertex_index"),
        ("vertex", "gl_InstanceID", "int", "instance_index"),
    ],
)
def test_wgsl_still_binds_the_builtins_it_has(
    tmp_path, stage, name, type_name, builtin
):
    code = _translate(tmp_path, _stage(stage, name, type_name), "wgsl")
    assert f"@builtin({builtin})" in code, code
    assert name not in code, code
    if validators.command("naga"):
        verdict = validators.validate("wgsl", code, stage)
        assert verdict.accepted, verdict.log + code


_CLOSEST_HIT = """shader Probe {
    struct Payload {
        vec4 color;
    }
    ray_closest_hit {
        buffer float* outp;
        void main(Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute) {
            mat4x3 m = gl_ObjectToWorldEXT;
            vec3 t = m[3];
            vec3 u = gl_WorldToObjectEXT[3];
            vec4 r = gl_ObjectToWorld3x4EXT[0];
            vec4 s = gl_WorldToObject3x4EXT[1];
            outp[0] = t.x + u.y + r.w + s.z + float(gl_IncomingRayFlagsEXT);
        }
    }
}
"""


def test_slang_reads_ray_flags_and_object_world_matrices_through_intrinsics(tmp_path):
    code = _translate(tmp_path, _CLOSEST_HIT, "slang")
    flat = re.sub(r"\s+", " ", code)
    assert "float3x4 m = ObjectToWorld3x4();" in flat, code
    # Column 3 of GLSL's mat4x3 is the translation, column 3 of the 3x4 matrix.
    assert "float3 t = m._m03_m13_m23;" in flat, code
    assert "(WorldToObject3x4())._m03_m13_m23" in flat, code
    # Column 0 of the transposed mat3x4 is row 0 of the 3x4 matrix, column 0 of the float4x3.
    assert "(ObjectToWorld4x3())._m00_m10_m20_m30" in flat, code
    assert "(WorldToObject4x3())._m01_m11_m21_m31" in flat, code
    assert "RayFlags()" in flat, code
    assert not re.search(r"\bgl_\w+", code), code
    if validators.command("slangc"):
        verdict = validators.validate("slang", code, "ray_closest_hit")
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize(
    "stage, name, type_name",
    [
        ("fragment", "gl_SamplePosition", "vec2"),
        ("compute", "gl_SMIDNV", "uint"),
        ("compute", "gl_SMCountNV", "uint"),
    ],
)
def test_slang_refuses_a_builtin_it_has_no_value_for(tmp_path, stage, name, type_name):
    with pytest.raises(SlangLoweringRefused, match=rf"built-in {name}\b"):
        _translate(tmp_path, _stage(stage, name, type_name), "slang")


def test_slang_refuses_an_unbound_builtin_read_in_a_helper(tmp_path):
    source = """shader Probe {
    uint sm() {
        return gl_SMIDNV;
    }
    compute {
        buffer uint* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            outp[0] = sm();
        }
    }
}
"""
    with pytest.raises(
        SlangLoweringRefused, match=r"built-in gl_SMIDNV in a helper function"
    ):
        _translate(tmp_path, source, "slang")


@pytest.mark.parametrize(
    "stage, name, type_name, semantic",
    [
        ("fragment", "gl_FrontFacing", "bool", "SV_IsFrontFace"),
        ("fragment", "gl_PointCoord", "vec2", "SV_PointCoord"),
        ("vertex", "gl_BaseInstance", "int", "SV_StartInstanceLocation"),
        ("vertex", "gl_VertexID", "int", "SV_VertexID"),
    ],
)
def test_slang_still_binds_the_builtins_it_has(
    tmp_path, stage, name, type_name, semantic
):
    code = _translate(tmp_path, _stage(stage, name, type_name), "slang")
    assert f": {semantic}" in code, code
    if validators.command("slangc"):
        verdict = validators.validate("slang", code, stage)
        assert verdict.accepted, verdict.log + code
