"""Array extents in SPIR-V may depend on pipeline constants."""

import re
import shutil
import subprocess

import pytest

import crosstl

MODULE = """
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpName %tile "tile"
NAME
OpDecorate %width SpecId 7
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%width = OpSpecConstant %uint 4
%more = OpSpecConstantOp %uint IAdd %width %one
%array = OpTypeArray %uint EXTENT
%ptr = OpTypePointer Workgroup %array
%element = OpTypePointer Workgroup %uint
%tile = OpVariable %ptr Workgroup
%main = OpFunction %void None %fn
%entry = OpLabel
%slot = OpAccessChain %element %tile %one
OpStore %slot %width
OpReturn
OpFunctionEnd
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "array.spvasm"
    path.write_text(source)
    return crosstl.translate(path, backend=target, format_output=False)


def _validate(tmp_path, code):
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        asm = tmp_path / "array-out.spvasm"
        binary = asm.with_suffix(".spv")
        asm.write_text(code)
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.1", asm, "-o", binary], check=True
        )
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", binary], check=True)


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("derived", [False, True])
def test_array_tracks_the_specialized_value_in_every_form(tmp_path, named, derived):
    source = MODULE.replace("NAME", 'OpName %width "width"' if named else "")
    source = source.replace("EXTENT", "%more" if derived else "%width")
    _validate(tmp_path, source)

    name = "width" if named else "spec_constant_7"
    size = f"({name} + 1)" if derived else name
    cgl = _translate(tmp_path, source, "cgl")
    assert f"groupshared uint tile[{size}];" in cgl
    assert f"shared uint tile[{size}];" in _translate(tmp_path, source, "glsl")
    assert f"var<workgroup> tile: array<u32, {size}>;" in _translate(
        tmp_path, source, "wgsl"
    )

    assembly = _translate(tmp_path, source, "spirv")
    width = re.search(r"OpDecorate (%\w+) SpecId 7\b", assembly).group(1)
    if derived:
        width = re.search(
            rf"(%\w+) = OpSpecConstantOp %\w+ IAdd {width} %\w+", assembly
        ).group(1)
    assert re.search(rf"OpTypeArray %\w+ {width}\b", assembly)
    _validate(tmp_path, assembly)


def test_named_ordinary_array_extent_is_still_a_literal(tmp_path):
    source = MODULE.replace("NAME", 'OpName %width "width"')
    source = (
        source.replace("OpDecorate %width SpecId 7", "")
        .replace("OpSpecConstant %uint 4", "OpConstant %uint 4")
        .replace("EXTENT", "%width")
    )
    assert "groupshared uint tile[4];" in _translate(tmp_path, source, "cgl")
