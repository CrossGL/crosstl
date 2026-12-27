"""Sample mask parameters in GLSL and Slang fragment entry points."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tools.coverage import validators

SHADE = "float4 shade(float2 uv, inout uint k) { k |= 4; return float4(uv, k, 1); }\n"


def translate(tmp_path, source, target="opengl", suffix="hlsl"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = {"opengl": "glsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log
    return code


def pixel(qualifier, body):
    return (
        f"float4 main(float2 uv : UV, {qualifier} uint m : SV_Coverage) : SV_Target "
        f"{{ {body} }}"
    )


@pytest.mark.parametrize("target", ["opengl", "gles"])
def test_written_mask_is_stored_as_an_int_word(tmp_path, target):
    source = pixel("out", "m = 3u; return float4(uv, 0, 1);")
    code = translate(tmp_path, source, target)
    assert "gl_SampleMask[0] = int(m);" in code
    assert "gl_SampleMaskIn" not in code


def test_inout_mask_starts_as_the_coverage(tmp_path):
    source = pixel("inout", "m &= 3u; return float4(uv, 0, 1);")
    code = translate(tmp_path, source)
    start = code.index("m = uint(gl_SampleMaskIn[0]);")
    assert start < code.index("3u") < code.index("gl_SampleMask[0] = int(m)")


def test_mask_is_written_at_every_return(tmp_path):
    source = pixel("inout", "if (uv.x > 0.5) { m = 1u; return 0; } return 1;")
    assert translate(tmp_path, source).count("gl_SampleMask[0] = int(m);") == 2


@pytest.mark.parametrize("target", ["opengl", "slang"])
def test_mask_is_written_after_a_result_that_changes_it(tmp_path, target):
    code = translate(tmp_path, SHADE + pixel("inout", "return shade(uv, m);"), target)
    written = "gl_SampleMask[0] = int(m)" if target == "opengl" else "m_out = m"
    assert code.index("m_result = shade(uv, m)") < code.index(written)


def rust_fragment(parameter, body):
    return (
        "#![no_std]\nuse spirv_std::glam::*;\nuse spirv_std::spirv;\n"
        f"#[spirv(fragment)]\npub fn main(uv: Vec2, color: &mut Vec4, {parameter}) {{ {body} }}\n"
    )


def test_rust_mask_arrays(tmp_path):
    source = rust_fragment(
        "#[spirv(sample_mask)] mask: &mut [u32; 1]",
        "*color = Vec4::new(uv.x, uv.y, 0.0, 1.0); mask[0] = 1;",
    )
    code = translate(tmp_path, source, suffix="rs")
    assert "uint mask[1];" in code and "gl_SampleMask[0] = int(mask[0]);" in code
    slang = translate(tmp_path, source, "slang", "rs")
    assert "out uint mask_word : SV_Coverage" in slang
    assert "mask_word = mask[0];" in slang

    source = rust_fragment(
        "#[spirv(sample_mask, flat)] mask: [u32; 1]",
        "*color = Vec4::new(uv.x, uv.y, (mask[0] & 1) as f32, 1.0);",
    )
    code = translate(tmp_path, source, suffix="rs")
    assert "mask[0] = uint(gl_SampleMaskIn[0]);" in code
    assert "gl_SampleMask[0]" not in code


def test_slang_sample_mask_output_exports_word_zero_at_each_return(tmp_path):
    source = rust_fragment(
        "#[spirv(sample_mask)] mask: &mut [u32; 1]",
        "*color = Vec4::new(uv.x, uv.y, 0.0, 1.0); "
        "if uv.x > 0.5 { mask[0] = 3; return; } mask[0] = 1;",
    )
    code = translate(tmp_path, source, "slang", "rs")
    assert "out uint mask_word : SV_Coverage" in code
    assert "uint mask[1];" in code
    assert code.count("mask_word = mask[0];") == 2


def test_slang_sample_mask_input_keeps_the_array_local(tmp_path):
    source = rust_fragment(
        "#[spirv(sample_mask, flat)] mask: [u32; 1]",
        "let mask_word: u32 = mask[0] & 1; "
        "*color = Vec4::new(uv.x, uv.y, mask_word as f32, 1.0);",
    )
    code = translate(tmp_path, source, "slang", "rs")
    assert "uint mask_word_ : SV_Coverage" in code
    assert "mask[0] = mask_word_;" in code
    assert "mask_word_ = mask[0]" not in code


def test_slang_sample_mask_never_silently_drops_a_word(tmp_path):
    source = rust_fragment(
        "#[spirv(sample_mask)] mask: &mut [u32; 2]",
        "*color = Vec4::new(uv.x, uv.y, 0.0, 1.0); mask[0] = 1; mask[1] = 2;",
    )
    with pytest.raises(TranslationDiagnostic, match="single 32-bit integer mask word"):
        translate(tmp_path, source, "slang", "rs")
