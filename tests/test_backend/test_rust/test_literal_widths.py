"""Unsuffixed Rust integer literals take the 64-bit type that their context asks for."""

import pytest

import crosstl
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
PRELUDE = """#![no_std]
use spirv_std::spirv;
const BIT: u64 = 1 << 40;
struct Pair { wide: u64, narrow: u32 }
fn mask(x: u64, y: u32) -> u64 { if y > 1 { return 1 << (y + 33); } x * (1 << 33) }
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [u32]) {
    let n = o[7];
    let w = n as u64;
    BODY
}
"""
CASES = {
    "let": ("let b: u64 = 1 << n; o[0] = (b >> 32) as u32;", "uint64_t(1) << n"),
    "signed": ("let b: i64 = -1 << 40; o[0] = (b >> 32) as u32;", "int64_t(1)"),
    "not": ("let b: u64 = !0; o[0] = (b >> 32) as u32;", "~uint64_t(0)"),
    "beside": ("o[0] = ((w | 1 << 40) >> 32) as u32;", "uint64_t(1) << 40"),
    "large": (
        "o[0] = ((w * 5_000_000_000) >> 32) as u32;",
        "uint64_t(5000000000)",
    ),
    "comparison": ("if w < 1 << 40 { o[0] = 1; }", "uint64_t(1) << 40"),
    "assignment": (
        "let mut m = w; m += 1 << 40; o[0] = (m >> 32) as u32;",
        "m += (uint64_t(1) << 40)",
    ),
    "branch": (
        "let b: u64 = if n > 1 { 3 << 33 } else { 0 }; o[0] = (b >> 32) as u32;",
        "uint64_t(3) << 33",
    ),
    "argument": ("o[0] = (mask(1 << 40, n) >> 32) as u32;", "mask((uint64_t(1) << 40)"),
    "field": (
        "let p = Pair { wide: 1 << 40, narrow: 1 }; o[0] = (p.wide >> 32) as u32 + p.narrow;",
        "wide: (uint64_t(1) << 40)",
    ),
    "constant": ("o[0] = (BIT >> 32) as u32;", "BIT = (uint64_t(1) << 40)"),
    "return": ("o[0] = (mask(w, n) >> 32) as u32;", "return (uint64_t(1) << (y + 33))"),
}


def translate(tmp_path, body, target):
    path = tmp_path / "widths.rs"
    path.write_text(PRELUDE.replace("BODY", body), encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("body,written", CASES.values(), ids=list(CASES))
def test_a_literal_has_the_width_of_its_context(tmp_path, body, written):
    assert written in translate(tmp_path, body, "cgl")


@pytest.mark.parametrize(
    "body,written",
    [
        ("let b: u32 = 1 << n; o[0] = b;", "uint b = (1 << n)"),
        ("let b = w + 1; o[0] = b as u32;", "(w + 1)"),
        ("let b = w >> 3; o[0] = b as u32;", "(w >> 3)"),
    ],
    ids=["32-bit", "beside-a-value", "shift-amount"],
)
def test_other_literals_keep_their_spelling(tmp_path, body, written):
    assert written in translate(tmp_path, body, "cgl")


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "rust"])
def test_output_compiles(tmp_path, target):
    body = "".join("{ " + body + " }" for body, _written in CASES.values())
    generated = translate(tmp_path, body, target)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log
