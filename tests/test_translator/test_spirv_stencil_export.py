"""SPIR-V output writes GLSL's ``gl_FragStencilRefARB`` as the ``FragStencilRefEXT`` built-in.

GL_ARB_shader_stencil_export names the fragment stencil reference ``gl_FragStencilRefARB``; GL_EXT_shader_stencil_export
and SPIR-V's ``SPV_EXT_shader_stencil_export`` call it ``gl_FragStencilRefEXT``/``FragStencilRefEXT``. SPIR-V output
knew only the EXT name, so a GLSL fragment shader writing the ARB name was refused as an assignment to an undeclared
variable.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

STENCIL = """#version 460
#extension GL_ARB_shader_stencil_export : require
layout(location = 0) out vec4 color;
void main() {
    gl_FragStencilRefARB = 3;
    color = vec4(0.0);
}
"""


@pytest.mark.parametrize("spelling", ["gl_FragStencilRefARB", "gl_FragStencilRefEXT"])
def test_a_written_stencil_reference_is_the_stencil_export_builtin(tmp_path, spelling):
    source = STENCIL.replace("gl_FragStencilRefARB", spelling)
    if spelling.endswith("EXT"):
        source = source.replace("GL_ARB_shader", "GL_EXT_shader")
    path = tmp_path / "stencil.frag"
    path.write_text(source, encoding="utf-8")
    spirv = crosstl.translate(str(path), backend="vulkan")

    assert "OpCapability StencilExportEXT" in spirv
    assert 'OpExtension "SPV_EXT_shader_stencil_export"' in spirv
    assert "StencilRefReplacingEXT" in spirv
    # Ids are numbers unless spirv-dis names them, so they are read from the declarations.
    variable = re.search(r"OpDecorate (%\w+) BuiltIn FragStencilRefEXT", spirv)[1]
    pointer = re.search(rf"{variable} = OpVariable (%\w+) Output", spirv)[1]
    integer = re.search(rf"{pointer} = OpTypePointer Output (%\w+)", spirv)[1]
    assert f"{integer} = OpTypeInt 32 1" in spirv
    three = re.search(rf"(%\w+) = OpConstant {integer} 3\b", spirv)[1]
    assert f"OpStore {variable} {three}" in spirv

    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        assembly = tmp_path / "stencil.spvasm"
        module = tmp_path / "stencil.spv"
        assembly.write_text(spirv, encoding="utf-8")
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.2", str(assembly), "-o", str(module)],
            check=True,
            capture_output=True,
        )
        validated = subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.2", str(module)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert validated.returncode == 0, validated.stderr
