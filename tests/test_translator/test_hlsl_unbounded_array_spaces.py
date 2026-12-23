"""An implicitly bound unbounded HLSL resource array takes a register space of its own when a resource follows it.

An unbounded array holds every register of its class from its first one up, so DXC refused the resource of the
same class that the generator numbered after it (``resource scale at register 1 overlaps with resource layers at
register 0, space 0``). See :mod:`crosstl.translator.codegen.hlsl_unbounded_array_spaces`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

FOLLOWED = """
shader main {
    texture2D layers[];
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp, StructuredBuffer<float> scale, uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            outp[i] = texelFetch(layers[NonUniformResourceIndex(i)], ivec2(0, 0), 0).x * scale[i];
        }
    }
}
"""

TWO_ARRAYS = """
shader main {
    texture2D a[];
    texture2D b[];
    texture2D c;
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp, uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            outp[i] = texelFetch(a[NonUniformResourceIndex(i)], ivec2(0, 0), 0).x
                + texelFetch(b[NonUniformResourceIndex(i)], ivec2(0, 0), 0).x
                + texelFetch(c, ivec2(0, 0), 0).x;
        }
    }
}
"""

LAST = """
shader main {
    texture2D before;
    texture2D layers[];
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp, uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            outp[i] = texelFetch(layers[NonUniformResourceIndex(i)], ivec2(0, 0), 0).x
                + texelFetch(before, ivec2(0, 0), 0).x;
        }
    }
}
"""

EXPLICIT_SPACE = """
shader main {
    texture2D layers[];
    texture2D fixed @binding(4) @set(2);
    texture2D after;
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp, uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            outp[i] = texelFetch(layers[NonUniformResourceIndex(i)], ivec2(0, 0), 0).x
                + texelFetch(fixed, ivec2(0, 0), 0).x + texelFetch(after, ivec2(0, 0), 0).x;
        }
    }
}
"""

COMBINED = """
shader main {
    sampler2D maps[];
    sampler2D other;
    fragment {
        vec4 main(vec2 uv @ TEXCOORD0, int layer @ TEXCOORD1) @ gl_FragColor {
            return texture(maps[nonuniformEXT(layer)], uv) + texture(other, uv);
        }
    }
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "shader.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_followed_array_takes_its_own_space(tmp_path):
    code = _translate(tmp_path, FOLLOWED)
    assert "Texture2D layers[] : register(t0, space1);" in code
    # scale stays in space 0; its number depends on how t and u registers are shared, not on the array.
    assert re.search(r"StructuredBuffer<float> scale : register\(t\d+\);", code)
    assert "RWStructuredBuffer<float> outp : register(u" in code


def test_each_followed_array_takes_a_space(tmp_path):
    code = _translate(tmp_path, TWO_ARRAYS)
    assert "Texture2D a[] : register(t0, space1);" in code
    assert "Texture2D b[] : register(t0, space2);" in code
    assert "Texture2D c : register(t0);" in code


def test_last_array_of_its_class_keeps_its_place(tmp_path):
    code = _translate(tmp_path, LAST)
    assert "Texture2D before : register(t0);" in code
    assert "Texture2D layers[] : register(t1);" in code


def test_own_space_is_above_the_spaces_the_program_names(tmp_path):
    code = _translate(tmp_path, EXPLICIT_SPACE)
    assert "Texture2D layers[] : register(t0, space3);" in code
    assert "Texture2D fixed : register(t4, space2);" in code
    assert "Texture2D after : register(t0);" in code


def test_combined_sampler_array_moves_texture_and_sampler(tmp_path):
    code = _translate(tmp_path, COMBINED)
    assert "Texture2D maps[] : register(t0, space1);" in code
    assert ": register(s0, space1);" in code
    assert "Texture2D other : register(t0);" in code
    assert "SamplerState otherSampler : register(s0);" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize(
    ("source", "profile", "entry"),
    [
        (FOLLOWED, "cs_6_6", "CSMain"),
        (TWO_ARRAYS, "cs_6_6", "CSMain"),
        (LAST, "cs_6_6", "CSMain"),
        (EXPLICIT_SPACE, "cs_6_6", "CSMain"),
        (COMBINED, "ps_6_6", "PSMain"),
    ],
)
@pytest.mark.parametrize("spirv", [False, True])
def test_dxc_accepts_the_registers(tmp_path, source, profile, entry, spirv):
    shader = tmp_path / "shader.hlsl"
    shader.write_text(_translate(tmp_path, source), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", profile, "-E", entry, str(shader)]
    command += ["-spirv", "-fspv-target-env=vulkan1.2"] if spirv else []
    command += ["-Fo", str(tmp_path / "shader.out")]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
