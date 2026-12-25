"""Texture arrays without a length in WebGL and GLSL ES, which have no such arrays.

See :mod:`crosstl.translator.semantics.webgl_unsized_arrays`.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)

SHADER = """
Texture2D textures[] : register(t0, space1); Texture2D base : register(t0); SamplerState state : register(s0);
MORE
float4 main(float4 p : SV_Position, float2 uv : TEXCOORD0, nointerpolation uint k : TEXCOORD1) : SV_Target {
    return base.Sample(state, uv) + VALUE;
}
"""


def _translate(tmp_path, value, backend, more=""):
    path = tmp_path / "shader.hlsl"
    source = SHADER.replace("VALUE", value).replace("MORE", more)
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if shutil.which("glslangValidator"):
        shader = tmp_path / "out.frag"
        shader.write_text(code, encoding="utf-8")
        result = subprocess.run(
            ["glslangValidator", str(shader)], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + code
    return code


@pytest.mark.parametrize(
    "value, size",
    [
        ("textures[k & 3].Sample(state, uv)", 4),
        ("textures[2].Sample(state, uv)", 3),
        # Any index: the 16 units of a stage less the one of the other texture.
        ("textures[NonUniformResourceIndex(k)].Sample(state, uv)", 15),
        ("textures[k].Sample(state, uv) * textures[k + 1].Load(int3(0, 0, 0))", 15),
    ],
)
def test_webgl_gets_a_length(tmp_path, value, size):
    code = _translate(tmp_path, value, "webgl")
    assert f"textures[{size}];" in code


def test_webgl_refuses_two_arrays_that_any_value_indexes(tmp_path):
    value = "textures[k].Sample(state, uv) + others[k].Sample(state, uv)"
    more = "Texture2D others[] : register(t0, space2);"
    with pytest.raises(ResourceArrayIndexUnboundedError):
        _translate(tmp_path, value, "webgl", more)


def test_gles_takes_the_units_that_are_left(tmp_path):
    value = "textures[NonUniformResourceIndex(k)].Sample(state, uv)"
    code = _translate(tmp_path, value, "gles")
    assert "gl_MaxTextureImageUnits - 1" in code
