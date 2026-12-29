"""WGSL exports the word written to the source mask on each fragment exit."""

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_entry_outputs import EntryOutputLoweringError
from tools.coverage import validators

RUST = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(fragment)]
pub fn main(uv: Vec2, color: &mut Vec4, #[spirv(sample_mask)] mask: &mut [u32; 1]) {
    *color = Vec4::new(uv.x, uv.y, 0.0, 1.0);
    mask[0] = 1;
}
"""

INOUT = """shader S {
    fragment {
        void main(vec4 p @ gl_FragCoord, inout int mask[1] @ gl_SampleMask) {
            int mask_sample_mask = 2;
            if (p.x < 1.0) { mask[0] = -1; return; }
            mask[0] += mask_sample_mask;
        }
    }
}"""


def translate(path, source, backend="wgsl"):
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("saved", [False, True])
def test_rust_mask_is_read_back_after_the_array_store(tmp_path, saved):
    shader = tmp_path / "sample.rs"
    if saved:
        hub = translate(shader, RUST, "cgl")
        assert "out uint mask[1] @ gl_SampleMask" in hub
        code = translate(tmp_path / "sample.cgl", hub)
    else:
        code = translate(shader, RUST)
    assert "@builtin(sample_mask) mask: u32" in code
    assert "var mask: array<u32, 1>;" in code
    assert code.count("mask[0] =") == 1
    assert code.index("mask[0] = u32(1);") < code.index(
        "return mainOutput(color, u32(mask[0]));"
    )


def test_signed_inout_samples_the_input_once_then_exports_on_both_exits(tmp_path):
    code = translate(tmp_path / "signed.cgl", INOUT)
    assert "@builtin(sample_mask) mask_sample_mask_1: u32" in code
    assert code.count("mask[0] = i32(mask_sample_mask_1);") == 1
    assert "var mask: array<i32, 1>;" in code
    early, tail, _ = code.split("return mainOutput(u32(mask[0]));")
    assert "mask[0] = -1;" in early
    assert "mask[0] += mask_sample_mask;" in tail


@pytest.mark.parametrize("mask", ["uint mask[2]", "float mask[1]", "uvec2 mask[1]"])
def test_a_sample_mask_must_be_one_integer_word(tmp_path, mask):
    with pytest.raises(EntryOutputLoweringError, match="one 32-bit integer"):
        translate(tmp_path / "unsupported.cgl", INOUT.replace("int mask[1]", mask))


@pytest.mark.parametrize("name, source", [("sample.rs", RUST), ("signed.cgl", INOUT)])
def test_masks_validate_under_the_installed_wgsl_compilers(tmp_path, name, source):
    if not validators.command("naga"):
        pytest.skip("naga is not installed")
    verdict = validators.validate("wgsl", translate(tmp_path / name, source))
    assert verdict.accepted, verdict.log
