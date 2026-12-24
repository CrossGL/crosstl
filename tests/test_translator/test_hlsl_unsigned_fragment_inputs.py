"""An ``int`` fragment input of ``gl_Layer`` or ``gl_ViewportIndex`` reaches HLSL through a ``uint`` system value.

The SPIR-V importer declares a fragment shader's ``BuiltIn Layer`` and ``BuiltIn ViewportIndex`` inputs as GLSL's
``int`` stage variables. HLSL output declared the entry parameter ``int``, which DXC's validator rejects
("SV_RenderTargetArrayIndex must be uint"); it is now a ``uint`` parameter converted to the ``int`` local the body
reads (:mod:`crosstl.translator.codegen.hlsl_extension_builtins`).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
shader main {
    fragment {
        float4 color @output @location(0);
        int gl_Layer @input @gl_Layer @flat;
        int vp @input @gl_ViewportIndex @flat;
        void main() {
            color = float4(float(gl_Layer - 1), float(vp), 0.0, 1.0);
        }
    }
}
"""


def _translate(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_int_inputs_are_read_through_uint_system_values(tmp_path):
    code = _translate(tmp_path)
    assert "uint cgl_Layer_layer : SV_RenderTargetArrayIndex" in code
    assert "uint cgl_vp_viewportIndex : SV_ViewportArrayIndex" in code
    assert "int cgl_Layer = int(cgl_Layer_layer);" in code
    assert "int cgl_vp = int(cgl_vp_viewportIndex);" in code
    assert "(cgl_Layer - 1)" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True])
def test_dxc_validates_the_inputs(tmp_path, spirv):
    shader = tmp_path / "out.hlsl"
    shader.write_text(_translate(tmp_path), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "ps_6_6", "-E", "PSMain", str(shader)]
    command += ["-spirv", "-fspv-target-env=vulkan1.2"] if spirv else []
    command += ["-Fo", str(tmp_path / "shader.out")]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
