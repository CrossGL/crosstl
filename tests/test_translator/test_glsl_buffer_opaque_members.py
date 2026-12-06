"""GLSL output refuses a storage buffer whose element type holds an opaque type.

GLSL interface blocks cannot hold opaque types (GLSL 4.60 section 4.3.9), so a buffer of structures that hold a
texture or sampler has no GLSL declaration. A Metal argument buffer that imports as one is flattened into separate
resources first (:mod:`crosstl.translator.semantics.metal_argument_buffers`); a form that cannot be flattened is
refused with a typed diagnostic instead of a block that glslang rejects.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_block_opaque_members import (
    opaque_block_member,
)
from crosstl.translator.diagnostics import TranslationDiagnostic

METAL_ARGUMENT_BUFFER = """
#include <metal_stdlib>
using namespace metal;

struct Slot {
    texture2d<float> tex;
};
kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]], device const Slot* slots [[buffer(2)]],
                  sampler smp [[sampler(0)]]) {
    uint i = id.x;
    uint k = uint(fin[0]) & 1u;
    outp[i] = slots[k].tex.sample(smp, float2(fin[i], 0.5), level(0.0)).x;
}
"""

NESTED_OPAQUE = """
shader main {
    struct Inner {
        texture2D tex;
    }
    struct Slot {
        float weight;
        Inner inner[2];
    }
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp @buffer(0), uvec3 id @gl_GlobalInvocationID,
                   StructuredBuffer<Slot> slots @buffer(1)) {
            uint i = id.x;
            buffer_store(outp, i, buffer_load(slots, i).weight);
        }
    }
}
"""

PLAIN_STRUCT = """
shader main {
    struct Slot {
        float weight;
        vec2 offset[2];
    }
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp @buffer(0), uvec3 id @gl_GlobalInvocationID,
                   StructuredBuffer<Slot> slots @buffer(1)) {
            uint i = id.x;
            buffer_store(outp, i, buffer_load(slots, i).weight + buffer_load(slots, i).offset[1].y);
        }
    }
}
"""

GLSL_TARGETS = ["opengl", "gles"]


def _write(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_metal_argument_buffer_of_textures_becomes_a_texture_array(tmp_path, target):
    code = crosstl.translate(
        _write(tmp_path, "probe.metal", METAL_ARGUMENT_BUFFER), backend=target
    )

    assert "Slot" not in code
    assert "slots_tex[" in code
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "probe.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [glslang, "-l", str(shader)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_opaque_member_of_a_nested_structure_is_refused(tmp_path, target):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(_write(tmp_path, "probe.cgl", NESTED_OPAQUE), backend=target)

    message = str(raised.value)
    assert "argument-buffer-unsupported" in message
    assert "argument buffer 'slots'" in message
    assert "member 'inner.tex'" in message


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_buffer_of_plain_structures_still_translates(tmp_path, target):
    code = crosstl.translate(
        _write(tmp_path, "probe.cgl", PLAIN_STRUCT), backend=target
    )

    assert "buffer slotsBuffer" in code
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "probe.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [glslang, "-l", str(shader)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _Generator:
    struct_member_types = {
        "Inner": {"tex": "texture2D"},
        "Slot": {"weight": "float", "inner": "Inner[2]"},
        "Loop": {"next": "Loop[1]", "value": "float"},
        "Counter": {"count": "atomic_uint"},
    }

    @staticmethod
    def map_type(name):
        return {"Texture2D": "sampler2D", "RWTexture2D<float>": "image2D"}.get(
            name, name
        )


@pytest.mark.parametrize(
    "element_type, expected",
    [
        ("float", None),
        ("vec4[3]", None),
        ("Slot", ("texture2D", ("inner", "tex"))),
        ("Slot[4]", ("texture2D", ("inner", "tex"))),
        ("Counter", ("atomic_uint", ("count",))),
        ("Texture2D", ("Texture2D", ())),
        ("RWTexture2D<float>", ("RWTexture2D<float>", ())),
        ("Loop", None),
    ],
)
def test_opaque_block_member_walks_structures_and_arrays(element_type, expected):
    assert opaque_block_member(_Generator(), element_type) == expected
