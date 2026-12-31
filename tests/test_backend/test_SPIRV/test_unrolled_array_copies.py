"""Recover complete SPIR-V array copies before individual stores reach the target passes."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.SPIRV import VulkanParser
from crosstl.backend.SPIRV.unrolled_array_copies import recover_array_copies


def _shader(n=32):
    # Copy the whole workgroup array to a private array, then change one
    # source element. The values already copied must survive the change.
    constants = "\n".join(f"%i{i} = OpConstant %int {i}" for i in range(n))
    copies = "\n".join(f"""%r{i} = OpAccessChain %shared_int %a %i{i}
%w{i} = OpAccessChain %local_int %b %i{i}
%x{i} = OpLoad %int %r{i}
OpStore %w{i} %x{i}""" for i in range(n))
    return f"""; SPIR-V
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpName %a "work"
OpName %b "snapshot"
OpDecorate %block BufferBlock
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%int = OpTypeInt 32 1
%n = OpConstant %int {n}
%arr = OpTypeArray %int %n
%shared = OpTypePointer Workgroup %arr
%local = OpTypePointer Function %arr
%shared_int = OpTypePointer Workgroup %int
%local_int = OpTypePointer Function %int
%block = OpTypeStruct %int
%ptr = OpTypePointer Uniform %block
%buf = OpTypePointer Uniform %int
{constants}
%a = OpVariable %shared Workgroup
%out = OpVariable %ptr Uniform
%main = OpFunction %void None %fn
%entry = OpLabel
%b = OpVariable %local Function
%last = OpAccessChain %shared_int %a %i{n-1}
OpStore %last %i7
{copies}
OpStore %last %i2
%read = OpAccessChain %local_int %b %i{n-1}
%value = OpLoad %int %read
%target = OpAccessChain %buf %out %i0
OpStore %target %value
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_full_copy_before_the_next_store(tmp_path, target):
    source = tmp_path / "array.spvasm"
    source.write_text(_shader())
    text = crosstl.translate(str(source), backend=target, format_output=False)
    assert "snapshot = work;" in text
    assert (
        text.index("work[31] = 7;")
        < text.index("snapshot = work;")
        < text.index("work[31] = 2;")
    )
    assert "snapshot[31]" in text
    assert "snapshot[0] =" not in text


def _parameter_shader():
    # Take the source through a pointer parameter, as in the OpenCL SDK
    # reduction. The destination still belongs to the callee.
    return (
        _shader()
        .replace(
            "%a = OpVariable %shared Workgroup", "%helper = OpTypeFunction %void %local"
        )
        .replace(
            "%entry = OpLabel",
            """%start = OpLabel
%data = OpVariable %local Function
%call = OpFunctionCall %void %save %data
OpReturn
OpFunctionEnd
%save = OpFunction %void None %helper
%a = OpFunctionParameter %local
%entry = OpLabel""",
        )
        .replace("OpAccessChain %shared_int", "OpAccessChain %local_int")
    )


@pytest.mark.parametrize("module", [_shader, _parameter_shader])
def test_valid_spirv_array_copy(tmp_path, module):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("SPIRV-Tools are not on PATH")
    source = tmp_path / "array.spvasm"
    source.write_text(module())
    binary = tmp_path / "array.spv"
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.0", str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.0", str(binary)], check=True)


def _instructions(text):
    return VulkanParser([("EOF", "")]).parse_spirv_assembly_instructions(text)


@pytest.mark.parametrize(
    "old,new",
    [
        ("%i3 = OpConstant", "%i3 = OpSpecConstant"),
        ("%n = OpConstant", "%n = OpSpecConstant"),
        ("%int 32\n%arr", "%int 33\n%arr"),
        ("%a %i11", "%a %i10"),
        ("%b %i9", "%b %i10"),
        ("OpStore %w5 %x5", "OpStore %w5 %x4"),
        ("OpStore %w10 %x10", "OpStore %w10 %x10 Volatile"),
        ("OpLoad %int %r14", "OpLoad %int %r14 Aligned 4"),
        ("OpStore %w21", "OpMemoryBarrier %i2 %i0\nOpStore %w21"),
        ("OpStore %w31 %x31", ""),
        ("OpDecorate %block", "OpDecorate %a Volatile\nOpDecorate %block"),
        ("OpDecorate %block", "OpDecorate %x16 RelaxedPrecision\nOpDecorate %block"),
        ("OpStore %target %value", "OpStore %target %x5"),
        ("OpReturn", "%again = OpLoad %int %r21\nOpReturn"),
        ("OpReturn", "OpStore %w9 %i2\nOpReturn"),
    ],
)
def test_retain_individual_accesses(old, new):
    text = _shader()
    assert text.count(old) == 1
    code = _instructions(text.replace(old, new))
    assert recover_array_copies(code) is code


def test_same_type_and_private_destination_required():
    text = _shader()
    # A destination supplied by the caller may alias the source.
    parameter = text.replace(
        "%b = OpVariable %local Function", "%b = OpFunctionParameter %local"
    )
    other_type = text.replace(
        "%local = OpTypePointer Function %arr",
        "%other = OpTypeArray %int %n\n%local = OpTypePointer Function %other",
    )
    for source in (parameter, other_type):
        code = _instructions(source)
        assert recover_array_copies(code) is code


def test_copies_from_parameters_keep_the_original_instruction_order():
    code = _instructions(_parameter_shader())
    before = next(i for i, inst in enumerate(code) if inst[0] == "%r0")
    after = next(i for i, inst in enumerate(code) if inst[2] == ["%last", "%i2"])
    copy = (None, "OpCopyMemory", ["%b", "%a"], code[before][3])
    assert recover_array_copies(code) == [*code[:before], copy, *code[after:]]
