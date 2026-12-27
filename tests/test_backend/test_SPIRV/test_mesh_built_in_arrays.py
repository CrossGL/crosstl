"""Mesh stages as DXC and slangc write them, one array for each built-in, in a module without debug names.

CrossGL has GLSL's blocks ``gl_MeshVerticesEXT`` and ``gl_MeshPrimitivesEXT`` (GL_EXT_mesh_shader).
"""

import re
import shutil
import subprocess

import pytest

from crosstl import translate

MODULE = """
               OpCapability Shader
               OpCapability MeshShadingEXT
               OpCapability Geometry
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %1 "main" %2 %3 %4 %5 %6 %7
               OpExecutionMode %1 LocalSize 1 1 1
               OpExecutionMode %1 OutputTrianglesEXT
               OpExecutionMode %1 OutputVertices 3
               OpExecutionMode %1 OutputPrimitivesEXT 1
               OpDecorate %2 BuiltIn LocalInvocationIndex
               OpDecorate %3 BuiltIn Position
               OpDecorate %5 BuiltIn PrimitiveTriangleIndicesEXT
               OpDecorate %6 BuiltIn PrimitiveId
               OpDecorate %6 PerPrimitiveEXT
               OpDecorate %7 BuiltIn CullPrimitiveEXT
               OpDecorate %7 PerPrimitiveEXT
               OpDecorate %4 Location 0
          %8 = OpTypeInt 32 0
          %9 = OpConstant %8 3
         %10 = OpConstant %8 1
         %11 = OpTypeFloat 32
         %12 = OpConstant %11 0
         %13 = OpConstant %11 1
         %14 = OpConstant %8 0
         %15 = OpConstant %8 2
         %16 = OpTypeVector %8 3
         %17 = OpConstantComposite %16 %14 %10 %15
         %18 = OpTypeInt 32 1
         %19 = OpConstant %18 0
         %20 = OpConstant %8 7
         %21 = OpConstant %8 4
         %22 = OpTypePointer Input %8
         %23 = OpTypeVector %11 4
         %24 = OpTypeArray %23 %9
         %25 = OpTypePointer Output %24
         %26 = OpTypeVector %11 2
         %27 = OpTypeArray %26 %9
         %28 = OpTypePointer Output %27
         %29 = OpTypeArray %16 %10
         %30 = OpTypePointer Output %29
         %31 = OpTypeArray %8 %10
         %32 = OpTypePointer Output %31
         %33 = OpTypeBool
         %34 = OpTypeArray %33 %10
         %35 = OpTypePointer Output %34
         %36 = OpTypeVoid
         %37 = OpTypeFunction %36
         %38 = OpTypePointer Output %23
         %39 = OpTypePointer Output %26
         %40 = OpTypePointer Output %16
         %41 = OpTypePointer Output %8
         %42 = OpTypePointer Output %33
          %2 = OpVariable %22 Input
          %3 = OpVariable %25 Output
          %4 = OpVariable %28 Output
          %5 = OpVariable %30 Output
          %6 = OpVariable %32 Output
          %7 = OpVariable %35 Output
          %1 = OpFunction %36 None %37
         %43 = OpLabel
         %44 = OpLoad %8 %2
               OpSetMeshOutputsEXT %9 %10
         %45 = OpConvertUToF %11 %44
         %46 = OpCompositeConstruct %23 %45 %12 %12 %13
         %47 = OpAccessChain %38 %3 %44
               OpStore %47 %46
         %48 = OpCompositeConstruct %26 %45 %13
         %49 = OpAccessChain %39 %4 %44
               OpStore %49 %48
         %50 = OpAccessChain %40 %5 %19
               OpStore %50 %17
         %51 = OpAccessChain %41 %6 %19
               OpStore %51 %20
         %52 = OpUGreaterThan %33 %44 %21
         %53 = OpAccessChain %42 %7 %19
               OpStore %53 %52
               OpReturn
               OpFunctionEnd
"""
# glslang's form: one array of a block, here without names.
BLOCKS = (
    MODULE.replace("%3 BuiltIn Position", "%60 Block")
    .replace(
        "               OpDecorate %5 BuiltIn PrimitiveTri",
        "               OpMemberDecorate %60 0 BuiltIn Position\n               OpDecorate %5 BuiltIn PrimitiveTri",
    )
    .replace(
        "         %24 = OpTypeArray %23 %9",
        "         %60 = OpTypeStruct %23\n         %24 = OpTypeArray %60 %9",
    )
    .replace("OpAccessChain %38 %3 %44", "OpAccessChain %38 %3 %44 %19")
)


def _translate(tmp_path, source, target):
    path = tmp_path / "mesh.spvasm"
    path.write_text(source, encoding="utf-8")
    return translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("source", [MODULE, BLOCKS], ids=["arrays", "blocks"])
def test_the_arrays_get_glsls_names(tmp_path, source):
    code = _translate(tmp_path, source, "cgl")
    assert re.search(r"gl_MeshVerticesEXT\[\w+\]\.gl_Position = ", code)
    assert "gl_PrimitiveTriangleIndicesEXT[0] = uint3(0, 1, 2);" in code
    if source is MODULE:
        assert "gl_MeshPrimitivesEXT[0].gl_PrimitiveID = 7;" in code
        assert "gl_MeshPrimitivesEXT[0].gl_CullPrimitiveEXT = " in code


def test_hlsl_has_the_built_ins_as_members(tmp_path):
    code = _translate(tmp_path, MODULE, "directx")
    for semantic in ("SV_Position", "SV_PrimitiveID", "SV_CullPrimitive"):
        assert semantic.lower() in code.lower()


@pytest.mark.parametrize("source", [MODULE, BLOCKS], ids=["arrays", "blocks"])
def test_the_round_trip_is_valid(tmp_path, source):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("needs spirv-as and spirv-val")
    code = _translate(tmp_path, source, "vulkan")
    for name, text in {"in": source, "out": code}.items():
        assembly, module = tmp_path / f"{name}.spvasm", tmp_path / f"{name}.spv"
        assembly.write_text(text, encoding="utf-8")
        environment = ["--target-env", "vulkan1.3"]
        subprocess.run(
            ["spirv-as", *environment, str(assembly), "-o", str(module)], check=True
        )
        subprocess.run(["spirv-val", *environment, str(module)], check=True)
