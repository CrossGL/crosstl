"""Casts between numbers and their bits that a target's own library lacks."""

import pytest

import crosstl
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
LONG_BITS = """
double a = double(f[0]);
int64_t b = doubleBitsToLong(a);
uint64_t c = uint64_t(b);
o[0] = uint(c >> 32);
double d = longBitsToDouble(b + int64_t(1));
uvec2 w = unpackDouble2x32(d);
o[1] = w.x + w.y;
f[1] = float(packDouble2x32(w));
"""
HALF_BITS = """
float16_t h = float16_t(f[0]);
uint16_t u = asuint16(h);
int16_t i = asint16(h);
o[0] = uint(u) + uint(int(i));
f[1] = float(asfloat16(uint16_t(u + uint16_t(1))));
f[2] = float(asfloat16(i));
"""


def shader(body):
    return (
        "shader main { compute { layout(local_size_x = 1) in; buffer uint* o; buffer float* f; void main() {"
        + body
        + "} } }"
    )


@pytest.mark.parametrize(
    "target,body",
    [
        (target, body)
        for body in (LONG_BITS, HALF_BITS)
        for target in (
            "directx",
            "opengl",
            "vulkan",
            "slang",
            "cuda",
            "hip",
            "opencl",
            "mojo",
        )
    ]
    + [("rust", LONG_BITS)],
    ids=lambda value: (
        {LONG_BITS: "long", HALF_BITS: "half"}.get(value, value)
        if isinstance(value, str)
        else None
    ),
)
def test_output_compiles(tmp_path, target, body):
    path = tmp_path / "bits.cgl"
    path.write_text(shader(body), encoding="utf-8")
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "literal,written",
    [
        ("1u64 << 40", "uint64_t(1) << 40"),
        ("-7i64 / 2", "int64_t(7)"),
        ("0xFFFF_FFFF_0000u64 >> 16", "uint64_t(281474976645120)"),
    ],
)
def test_a_64_bit_rust_literal_keeps_its_width(tmp_path, literal, written):
    path = tmp_path / "literal.rs"
    path.write_text(
        """#![no_std]
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [u32]) {
    let a = LITERAL;
    o[0] = (a >> 8) as u32;
}
""".replace("LITERAL", literal),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert written in code
