"""Fragment built-in inputs in SPIR-V.

Vulkan requires ``Flat`` on every integer fragment input, built-ins included (``VUID-StandaloneSpirv-Flat-04744``;
glslang decorates ``gl_SampleID`` and ``gl_FragSizeEXT`` so). ``gl_SampleID`` and HLSL's ``SV_SampleIndex`` are the
``SampleId`` built-in (``SampleRateShading``). A pixel input struct shared with the vertex stage may carry
``[[vk::builtin("PointSize")]]``, which a fragment shader cannot declare: when nothing reads that member it takes an
undefined value instead of an interface variable, and reading it is refused.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.spirv_friendly_names import friendly_spirv


def _translate(tmp_path, source, name, backend="vulkan", **options):
    path = tmp_path / name
    path.write_text(source)
    if backend == "vulkan":
        options["format_output"] = False
        return friendly_spirv(crosstl.translate(str(path), backend=backend, **options))
    return crosstl.translate(str(path), backend=backend, **options)


def _spirv_val(tmp_path, code):
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        return
    asm = tmp_path / "out.spvasm"
    asm.write_text(code)
    binary = tmp_path / "out.spv"
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(asm), "-o", str(binary)],
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def _decorations(code, name):
    return sorted(
        line.split(f"%{name} ", 1)[1]
        for line in code.splitlines()
        if line.strip().startswith(f"OpDecorate %{name} ")
    )


def test_integer_fragment_builtins_are_flat(tmp_path):
    source = """#version 450
#extension GL_EXT_fragment_invocation_density : require
layout(location = 0) out vec4 color;
void main() { color = vec4(float(gl_FragSizeEXT.x + gl_FragInvocationCountEXT + gl_SampleID)); }
"""
    code = _translate(tmp_path, source, "density.frag")
    assert _decorations(code, "gl_FragSizeEXT") == ["BuiltIn FragSizeEXT", "Flat"]
    assert _decorations(code, "gl_SampleID") == ["BuiltIn SampleId", "Flat"]
    assert "OpCapability SampleRateShading" in code
    _spirv_val(tmp_path, code)


def test_hlsl_sample_index_is_the_sample_id_builtin(tmp_path):
    source = """
float4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target {
    return float4(p.xy, s, 1);
}
"""
    code = _translate(tmp_path, source, "sample.frag.hlsl", source_backend="directx")
    assert _decorations(code, "gl_SampleID") == ["BuiltIn SampleId", "Flat"]
    _spirv_val(tmp_path, code)


def test_rust_sample_mask_words_are_converted_after_the_load(tmp_path):
    source = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(fragment)]
pub fn main(uv: Vec2, #[spirv(sample_mask, flat)] mask: [u32; 1], color: &mut Vec4) {
    *color = Vec4::new(uv.x, uv.y, (mask[0] & 1) as f32, 1.0);
}
"""
    code = _translate(tmp_path, source, "mask.rs")
    mask = next(
        line.split()[1] for line in code.splitlines() if "BuiltIn SampleMask" in line
    )
    assert any(
        "OpLoad %_arr_int_" in line and line.split()[-1] == mask
        for line in code.splitlines()
    )
    assert _decorations(code, mask[1:]) == ["BuiltIn SampleMask", "Flat"]
    assert "OpBitcast %uint " in code
    assert "OpCompositeConstruct %_arr_uint_" in code
    _spirv_val(tmp_path, code)


def test_only_the_fragment_sample_mask_input_is_flat(tmp_path):
    source = """#version 450
layout(location = 0) out vec4 color;
void main() {
    color = vec4(float(gl_SampleMaskIn[0] & 1));
    gl_SampleMask[0] = gl_SampleMaskIn[0] & 5;
}
"""
    code = _translate(tmp_path, source, "masks.frag")
    masks = {
        line.split()[1] for line in code.splitlines() if "BuiltIn SampleMask" in line
    }
    variables = {
        line.split()[-1]: line.split()[0]
        for line in code.splitlines()
        if "OpVariable" in line and line.split()[0] in masks
    }
    assert len(masks) == 2 and set(variables) == {"Input", "Output"}
    assert _decorations(code, variables["Input"][1:]) == ["BuiltIn SampleMask", "Flat"]
    assert _decorations(code, variables["Output"][1:]) == ["BuiltIn SampleMask"]
    _spirv_val(tmp_path, code)


def test_mismatched_sample_mask_lengths_are_refused(tmp_path):
    source = """
shader Probe {
    struct FragmentInput { vec2 uv; uint mask[2] @ gl_SampleMaskIn; };
    fragment {
        vec4 main(FragmentInput input) @ gl_FragColor {
            return vec4(input.uv, float(input.mask[1] & 1u), 1.0);
        }
    }
}
"""
    with pytest.raises(TranslationDiagnostic, match="SampleMask input expects"):
        _translate(tmp_path, source, "mask.cgl")


SHARED_STRUCT = """
struct VSOutput {
    float4 Pos : SV_POSITION;
    [[vk::location(0)]] float2 UV : TEXCOORD0;
    [[vk::builtin("PointSize")]] float PSize : PSIZE;
};
float4 main(VSOutput input) : SV_TARGET { return float4(input.UV, READ, 1.0); }
"""


def test_unread_point_size_member_of_a_pixel_input_is_not_an_interface(tmp_path):
    code = _translate(
        tmp_path,
        SHARED_STRUCT.replace("READ", "0.0"),
        "points.frag.hlsl",
        source_backend="directx",
    )
    assert "BuiltIn PointSize" not in code
    assert "OpUndef" in code
    _spirv_val(tmp_path, code)


def test_read_point_size_member_of_a_pixel_input_is_refused(tmp_path):
    with pytest.raises(TranslationDiagnostic, match="gl_PointSize"):
        _translate(
            tmp_path,
            SHARED_STRUCT.replace("READ", "input.PSize"),
            "points.frag.hlsl",
            source_backend="directx",
        )


def test_a_member_of_that_name_in_another_struct_is_not_a_read(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Uniforms { float pointSize; };
struct Point { float4 position [[position]]; float pointSize [[point_size]]; half4 color; };
vertex Point vs(uint v [[vertex_id]], const device float4* p [[buffer(0)]], constant Uniforms& u [[buffer(1)]]) {
    Point o;
    o.position = p[v];
    o.pointSize = u.pointSize;
    o.color = half4(p[v]);
    return o;
}
fragment half4 fs(Point in [[stage_in]]) { return in.color; }
"""
    code = _translate(tmp_path, source, "points.metal")
    assert code.count("BuiltIn PointSize") == 1
    _spirv_val(tmp_path, code)
    with pytest.raises(TranslationDiagnostic, match="gl_PointSize"):
        _translate(
            tmp_path,
            source.replace("return in.color", "return in.pointSize"),
            "r.metal",
        )
