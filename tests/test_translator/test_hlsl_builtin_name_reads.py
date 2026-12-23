"""HLSL output reads gl_SamplePosition through SV_SampleIndex and refuses every other built-in it has no value for.

The generator emitted a built-in it did not bind under its GLSL name, an undeclared HLSL identifier
(``float2 x = gl_SamplePosition;``, ``outp[i] = gl_SMIDNV;``).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.hlsl_refusals import DirectXLoweringRefused

ENTRY = """
shader S {
    fragment {
        layout(location = 0) out vec4 color;
        void main() {
            vec2 x = gl_SamplePosition;
            color = vec4(x, 0.0, 1.0);
        }
    }
}
"""

HELPER = """
shader S {
    fragment {
        layout(location = 0) out vec4 color;
        vec2 offset(float k) {
            return gl_SamplePosition * k;
        }
        void main() {
            color = vec4(offset(2.0), float(gl_SampleID), 1.0);
        }
    }
}
"""

MEMBER = """
shader S {
    struct FragIn {
        vec2 uv @ TEXCOORD0;
        uint s @ gl_SampleID;
    };
    fragment {
        vec4 main(FragIn input) @ gl_FragColor {
            return vec4(gl_SamplePosition + input.uv, float(input.s), 1.0);
        }
    }
}
"""

GLSL = """#version 460
layout(location = 0) out vec4 color;
vec2 position() { return gl_SamplePosition; }
void main() {
    color = vec4(position(), gl_SamplePosition.y, float(gl_SampleID));
}
"""

COMPUTE = """
shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = NAME;
        }
    }
}
"""

POSITION = "(GetRenderTargetSamplePosition(int({index})) + 0.5)"


def _translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx")


def test_entry_read_takes_the_sample_index(tmp_path):
    code = _translate(tmp_path, ENTRY)
    assert "uint _crossglSampleIndex : SV_SampleIndex" in code
    position = POSITION.format(index="_crossglSampleIndex")
    assert f"float2 _crossglSamplePosition = {position};" in code
    assert "float2 x = _crossglSamplePosition;" in code
    assert "gl_SamplePosition" not in code


def test_helper_read_reuses_the_sample_index_input(tmp_path):
    code = _translate(tmp_path, HELPER)
    assert code.count("SV_SampleIndex") == 1
    assert "float2 offset(float k, float2 _crossglSamplePosition)" in code
    assert "return (_crossglSamplePosition * k);" in code
    position = POSITION.format(index="cgl_SampleID_bits")
    assert f"offset(2.0, {position})" in code
    assert "gl_SamplePosition" not in code


def test_input_structure_member_carries_the_sample_index(tmp_path):
    code = _translate(tmp_path, MEMBER)
    assert code.count("SV_SampleIndex") == 1
    assert POSITION.format(index="input.s") in code
    assert "gl_SamplePosition" not in code


def test_glsl_source_reads_the_sample_position(tmp_path):
    code = _translate(tmp_path, GLSL, ".frag")
    assert code.count("SV_SampleIndex") == 1
    assert "float2 position(float2 _crossglSamplePosition)" in code
    assert f"{POSITION.format(index='cgl_SampleID_bits')}.y" in code
    assert "gl_SamplePosition" not in code


def test_dx10_has_no_sample_positions():
    ast = crosstl.translator.parse(ENTRY)
    with pytest.raises(DirectXLoweringRefused, match="Shader Model 4.1"):
        HLSLCodeGen(target_profile="dx10").generate(ast)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("gl_SMIDNV", "streaming-multiprocessor or warp identifiers"),
        ("gl_WarpIDNV", "streaming-multiprocessor or warp identifiers"),
        ("gl_SMCountNV", "streaming-multiprocessor or warp identifiers"),
        ("gl_WarpsPerSMNV", "streaming-multiprocessor or warp identifiers"),
        ("uint(gl_DeviceIndex)", "adapter node"),
        ("gl_QuadGroupInvocationID", "quad group"),
    ],
)
def test_builtin_without_a_counterpart_is_refused(tmp_path, name, reason):
    with pytest.raises(DirectXLoweringRefused, match=reason):
        _translate(tmp_path, COMPUTE.replace("NAME", name))


def test_unbound_fragment_builtin_is_refused(tmp_path):
    source = ENTRY.replace(
        "vec2 x = gl_SamplePosition;", "vec2 x = gl_BaryCoordSmoothAMD;"
    )
    with pytest.raises(DirectXLoweringRefused, match="SV_Barycentrics"):
        _translate(tmp_path, source)


def test_builtin_the_program_declares_is_kept(tmp_path):
    source = COMPUTE.replace(
        "outp[i] = NAME;",
        "uint gl_DeviceIndex = 2u;\n            outp[i] = gl_DeviceIndex;",
    )
    code = _translate(tmp_path, source)
    assert "uint gl_DeviceIndex = 2u;" in code
    assert "outp[i] = gl_DeviceIndex;" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize(
    ("source", "suffix"),
    [(ENTRY, ".cgl"), (HELPER, ".cgl"), (MEMBER, ".cgl"), (GLSL, ".frag")],
    ids=["entry", "helper", "member", "glsl"],
)
def test_dxc_compiles_the_sample_position(tmp_path, source, suffix):
    # DXIL only: DXC's SPIR-V back end has no GetRenderTargetSamplePosition ("no equivalent ... in Vulkan").
    shader = tmp_path / "shader.hlsl"
    shader.write_text(_translate(tmp_path, source, suffix), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "ps_6_0", "-E", "PSMain", str(shader)]
    command += ["-Fo", str(tmp_path / "shader.dxil")]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
