"""CrossGL built-ins that Mojo output reads by name: lowered to a ``max.gpu`` value, or refused by name.

A ``gl_`` built-in that no ``max.gpu`` value computes used to be copied into the Mojo output verbatim
(``var x: Int32 = gl_VertexIndex``), where Mojo reads an undeclared name. ``gl_SMIDNV`` is ``max.gpu``'s
``sm_id()``.
"""

from __future__ import annotations

import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import MojoRefusal
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler

# (built-in, CrossGL type, stage): every name the Mojo output copied verbatim before.
UNMAPPED_BUILTINS = (
    ("gl_BaseInstance", "int", "vertex"),
    ("gl_BaseVertex", "int", "vertex"),
    ("gl_DrawID", "int", "vertex"),
    ("gl_InstanceIndex", "int", "vertex"),
    ("gl_VertexIndex", "int", "vertex"),
    ("gl_HelperInvocation", "bool", "fragment"),
    ("gl_Layer", "int", "fragment"),
    ("gl_PrimitiveID", "int", "fragment"),
    ("gl_SampleID", "int", "fragment"),
    ("gl_SamplePosition", "vec2", "fragment"),
    ("gl_ViewportIndex", "int", "fragment"),
    ("gl_RayTmaxEXT", "float", "ray_closest_hit"),
    ("gl_ObjectToWorldEXT", "mat4x3", "ray_closest_hit"),
    ("gl_ObjectToWorld3x4EXT", "mat3x4", "ray_closest_hit"),
    ("gl_WorldToObjectEXT", "mat4x3", "ray_closest_hit"),
    ("gl_WorldToObject3x4EXT", "mat3x4", "ray_closest_hit"),
    ("gl_WarpIDNV", "uint", "compute"),
    ("gl_WarpsPerSMNV", "uint", "compute"),
    ("gl_SMCountNV", "uint", "compute"),
)

# How a probe stores one component of a value of each type in its float buffer.
_STORES = {
    "int": "float(x)",
    "uint": "float(x)",
    "float": "x",
    "bool": "x ? 1.0 : 0.0",
    "vec2": "x.x",
    "mat4x3": "x[0][0]",
    "mat3x4": "x[0][0]",
}


def _probe(name, type_name, stage):
    body = f"""            uint i = 0u;
            {type_name} x = {name};
            outp[i] = {_STORES[type_name]};"""
    if stage == "compute":
        return f"""shader Probe {{
    compute {{
        buffer float* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
{body}
        }}
    }}
}}
"""
    if stage == "vertex":
        return f"""shader Probe {{
    vertex {{
        buffer float* outp;
        vec4 main() @ gl_Position {{
{body}
            return vec4(0.0);
        }}
    }}
}}
"""
    if stage == "fragment":
        return f"""shader Probe {{
    fragment {{
        buffer float* outp;
        vec4 main() @ gl_FragColor {{
{body}
            return vec4(0.0);
        }}
    }}
}}
"""
    return f"""shader Probe {{
    struct Payload {{
        vec4 color;
    }}
    {stage} {{
        buffer float* outp;
        void main(Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute) {{
{body}
        }}
    }}
}}
"""


def _translate(tmp_path, source):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="mojo")


@pytest.mark.parametrize(
    "name,type_name,stage", UNMAPPED_BUILTINS, ids=[n for n, _, _ in UNMAPPED_BUILTINS]
)
def test_unmapped_builtin_read_is_refused_by_name(tmp_path, name, type_name, stage):
    with pytest.raises(
        MojoRefusal, match=rf"the CrossGL built-in {name} has no Mojo spelling"
    ):
        _translate(tmp_path, _probe(name, type_name, stage))


SM_ID = """shader Probe {
    compute {
        buffer uint* outp;
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        uint next_sm() {
            return gl_SMIDNV + 1u;
        }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = gl_SMIDNV * 2u + next_sm();
        }
    }
}
"""


def test_sm_id_builtin_reads_max_gpu_sm_id(tmp_path):
    code = _translate(tmp_path, SM_ID)

    assert "gl_SMIDNV" not in code
    # The kernel and its helper each read the multiprocessor index once, as max.gpu's Int.
    assert code.count("var streaming_multiprocessor_id: UInt32 = UInt32(sm_id())") == 2
    assert "outp[Int(i)] = ((streaming_multiprocessor_id * 2) + next_sm())" in code


def test_sm_id_kernel_compiles_with_mojo(tmp_path):
    mojo = find_mojo_compiler()
    source = tmp_path / "kernel.mojo"
    source.write_text(_translate(tmp_path, SM_ID))
    result = subprocess.run(
        [
            mojo,
            "build",
            "--emit",
            "llvm",
            "--disable-warnings",
            str(source),
            "-o",
            str(tmp_path / "kernel.ll"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
