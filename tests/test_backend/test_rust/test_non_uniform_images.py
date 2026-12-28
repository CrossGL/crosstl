"""rust-gpu's descriptor indexing capabilities apply to the module's sampled arrays."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from crosstl.backend.Rust.RustCrossGLCodeGen import RustToCrossGLConverter
from crosstl.backend.Rust.RustLexer import RustLexer
from crosstl.backend.Rust.RustParser import RustParser

_CAPABILITIES = (
    'r#"OpExtension "SPV_EXT_descriptor_indexing""#, '
    '"OpCapability ShaderNonUniform", "OpCapability SampledImageArrayNonUniformIndexing"'
)
_DECLARATION = "unsafe { core::arch::asm!(" + _CAPABILITIES + "); }"
_SOURCE = """
#![feature(asm_experimental_arch)]
use spirv_std::{Image, Sampler, RuntimeArray, spirv};
use spirv_std::glam::*;
#[spirv(compute(threads(64, 1, 1)))]
pub fn main(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
    #[spirv(descriptor_set = 0, binding = 2)] tex: &[Image!(2D, type=f32, sampled); 2],
    #[spirv(descriptor_set = 0, binding = 3)] sam: &Sampler,
) {
    let i = id.x as usize;
    let k = (fin[i] as i32 & 1) as usize;
    let a: Vec4 = tex[k].sample_by_lod(*sam, Vec2::new(fin[i], 0.5), 0.0);
    DECLARE
    let b: Vec4 = tex[1].sample_by_lod(*sam, Vec2::new(fin[i], 0.5), 0.0);
    outp[i] = a.x + b.y;
}
"""


def _parse(source):
    return RustParser(RustLexer(source).tokenize()).parse()


def test_declarations_apply_to_earlier_samples_but_not_to_buffers_or_subsequent_modules():
    converter = RustToCrossGLConverter()
    program = _parse(_SOURCE.replace("DECLARE", _DECLARATION))
    code = converter.generate(program)
    assert "tex[NonUniformResourceIndex(k)]" in code
    assert "tex[1]" in code
    assert "fin[i]" in code and "outp[i]" in code
    assert code.count("NonUniformResourceIndex") == 1
    assert "asm!" not in code
    assert "tex[NonUniformResourceIndex(k)]" in converter.generate(program)
    code = converter.generate(_parse(_SOURCE.replace("DECLARE", "")))
    assert "tex[k]" in code and "NonUniformResourceIndex" not in code


@pytest.mark.parametrize("runtime", [False, True])
def test_declarations_in_a_selected_index_keep_the_cast_and_the_value(runtime):
    source = _SOURCE.replace("DECLARE", "").replace(
        "use spirv_std::glam::*;", "use spirv_std::glam::*;\nuse core::arch::asm;"
    )
    index = "({ " + _DECLARATION.replace("core::arch::asm!", "asm!") + " k }) as usize"
    if runtime:
        source = (
            source.replace(
                "[Image!(2D, type=f32, sampled); 2]",
                "RuntimeArray<Image!(2D, type=f32, sampled)>",
            )
            .replace("tex[k]", "unsafe { tex.index(" + index + ") }")
            .replace("tex[1]", "unsafe { tex.index(1) }")
        )
    else:
        source = source.replace("tex[k]", "tex[" + index + "]")
    code = RustToCrossGLConverter().generate(_parse(source))
    assert "tex[NonUniformResourceIndex(uint(k))]" in code
    assert "tex[1]" in code and "lambda" not in code


@pytest.mark.parametrize(
    "declaration",
    [
        _DECLARATION.replace("core::arch::asm!", "other::asm!"),
        _DECLARATION.replace("core::arch::asm!", "asm!"),
        _DECLARATION.replace(_CAPABILITIES, '"OpCapability ShaderNonUniform"'),
        _DECLARATION.replace(_CAPABILITIES, _CAPABILITIES + ', "OpNop"'),
        _DECLARATION.replace(_CAPABILITIES, _CAPABILITIES + ", in(reg) k"),
        _DECLARATION.replace("ShaderNonUniform", r"ShaderNonUniform\nOpNop"),
        _DECLARATION.replace("SPV_EXT_descriptor_indexing", "SPV_KHR_ray_tracing"),
    ],
)
def test_executable_or_unrecognized_assembly_stays_refused(declaration):
    with pytest.raises(RustImportRefused, match="inline assembly"):
        RustToCrossGLConverter().generate(
            _parse(_SOURCE.replace("DECLARE", declaration))
        )


def test_a_module_alias_named_core_does_not_qualify_as_the_standard_asm_macro():
    source = _SOURCE.replace("DECLARE", _DECLARATION).replace(
        "use spirv_std::glam::*;", "use spirv_std::glam::*;\nuse vendor as core;"
    )
    with pytest.raises(RustImportRefused, match="inline assembly"):
        RustToCrossGLConverter().generate(_parse(source))
