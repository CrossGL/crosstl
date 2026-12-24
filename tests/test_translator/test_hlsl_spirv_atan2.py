"""SPIR-V ``Atan2`` imported as CrossGL's two-argument ``atan``, so HLSL output writes HLSL's ``atan2``.

GLSL.std.450 ``Atan2`` is GLSL's ``atan(y, x)`` (GLSL.std.450 extended instruction set, section 2.1; GLSL 4.60
section 8.1), and CrossGL spells it the same way. The SPIR-V importer wrote ``atan2(y, x)``, the CrossGL name Metal's
``atan2`` imports to, so the HLSL generator emitted the helper that reproduces Metal's ``atan2`` (a polynomial with
Metal's signed-zero rules) instead of HLSL's ``atan2``, which DXC lowers back to GLSL.std.450 ``Atan2``. The helper's
results differ from the driver's ``Atan2`` in the last bits, so spirv->hlsl Atan2 did not compute what the source
computes.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

# glslang's SPIR-V for ``r = atan(a0, a1)`` on two vec3s.
ATAN2 = """OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpName %main "main"
OpName %B "B"
OpMemberName %B 0 "values"
OpName %buf "buf"
OpDecorate %_arr ArrayStride 16
OpMemberDecorate %B 0 Offset 0
OpDecorate %B Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%v3float = OpTypeVector %float 3
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%int_0 = OpConstant %int 0
%int_1 = OpConstant %int 1
%int_2 = OpConstant %int 2
%uint_3 = OpConstant %uint 3
%_arr = OpTypeArray %v3float %uint_3
%B = OpTypeStruct %_arr
%_ptr_B = OpTypePointer StorageBuffer %B
%buf = OpVariable %_ptr_B StorageBuffer
%_ptr_v3 = OpTypePointer StorageBuffer %v3float
%main = OpFunction %void None %fn
%entry = OpLabel
%p0 = OpAccessChain %_ptr_v3 %buf %int_0 %int_0
%y = OpLoad %v3float %p0
%p1 = OpAccessChain %_ptr_v3 %buf %int_0 %int_1
%x = OpLoad %v3float %p1
%r = OpExtInst %v3float %1 Atan2 %y %x
%p2 = OpAccessChain %_ptr_v3 %buf %int_0 %int_2
OpStore %p2 %r
OpReturn
OpFunctionEnd
"""


def _translate(tmp_path, backend):
    path = tmp_path / "atan2.spvasm"
    path.write_text(ATAN2, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _calls(code, name):
    return re.search(rf"(?<![\w.]){name}\s*\(", code) is not None


def test_spirv_atan2_imports_as_two_argument_atan(tmp_path):
    crossgl = _translate(tmp_path, "cgl")
    assert _calls(crossgl, "atan")
    assert not _calls(crossgl, "atan2")


def test_spirv_atan2_writes_the_hlsl_intrinsic(tmp_path):
    code = _translate(tmp_path, "directx")
    assert _calls(code, "atan2")
    assert "__crossgl_atan2" not in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
def test_spirv_atan2_hlsl_compiles_with_dxc(tmp_path):
    (tmp_path / "out.hlsl").write_text(_translate(tmp_path, "directx"), "utf-8")
    result = subprocess.run(
        [shutil.which("dxc"), "-T", "cs_6_6", "-E", "CSMain", "out.hlsl"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
