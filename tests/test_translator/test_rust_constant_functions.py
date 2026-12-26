"""Rust's ``const fn`` in constants, statics and array lengths, which shader languages cannot run at compile time."""

import zlib

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ["rust", "directx", "opengl", "vulkan", "wgsl", "slang"]

PROGRAM = """
use spirv_std::spirv;
const fn tri(n: usize) -> usize { n * (n + 1) / 2 }
const fn gcd(a: u32, b: u32) -> u32 { if b == 0 { a } else { gcd(b, a % b) } }
const fn log2(mut n: usize) -> usize { let mut r = 0; while n > 1 { n >>= 1; r += 1; } r }
const fn pick(k: u32) -> i32 { match k { 0 | 1 => -5, 2..=4 => return 7, _ => (k as i32) << 2 } }
const fn half(x: f32) -> f32 { x * 0.5 }
const fn table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        loop {
            if k == 8 { break; }
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
struct Shape;
impl Shape {
    const W: usize = 4;
    const V: usize = Self::times(2) + 1;
    const fn times(n: usize) -> usize { n * Self::W }
}
const M: usize = 3;
const N: usize = tri(M);
const BITS: usize = log2(N * 4) + 1;
const HALF: f32 = half(3.0);
static CRC: [u32; 256] = table();
static WEIGHTS: [f32; tri(3)] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [u32],
         #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] f: &mut [f32]) {
    const Q: i32 = pick(9);
    let mut t = [0u32; N];
    let u: [u32; Shape::times(2)] = [3; Shape::times(2)];
    for i in 0..N { t[i] = i as u32 * gcd(48, 36); }
    let mut crc = 0xFFFFFFFFu32;
    for i in 1..4 { crc = CRC[((crc ^ o[i]) & 0xFF) as usize] ^ (crc >> 8); }
    o[0] = !crc;
    o[1] = t[N - 1];
    o[2] = BITS as u32 + Q as u32 + u[7];
    o[3] = Shape::V as u32;
    f[0] = HALF + WEIGHTS[tri(2) + 2];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_constant_functions_have_their_values(tmp_path, target):
    source = PROGRAM.replace("* gcd(48, 36)", "* G").replace(
        "const M:", "const G: u32 = gcd(48, 36);\nconst M:"
    )
    words, floats = kernel_values(
        tmp_path,
        source,
        target,
        [("I", [0, 65, 66, 67]), ("f", [0.0])],
        1,
        suffix=".rs",
    )
    assert list(words) == [zlib.crc32(b"ABC"), 60, 5 + 36 + 3, 9]
    assert list(floats) == [7.5]


def _translated(tmp_path, source, target="cgl"):
    path = tmp_path / "shader.rs"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_function_for_constants_alone_is_dropped(tmp_path):
    code = _translated(tmp_path, PROGRAM)
    # ``gcd`` calls itself, which HLSL and GLSL forbid; here the entry point calls it too.
    assert "gcd(" in code and "log2(" not in code and "table(" not in code


@pytest.mark.parametrize(
    "item",
    [
        "const fn f(n: u32) -> u32 { n - 1 }\nconst X: u32 = f(0);",
        "const fn f(n: u8) -> u8 { n * 2 }\nconst X: u8 = f(200);",
        "const fn f(n: u32) -> u32 { loop { if n == 1 { break; } } 1 }\nconst X: u32 = f(0);",
        "const fn f(n: usize) -> u32 { [1u32, 2][n] }\nconst X: u32 = f(2);",
        "const fn f(n: u32) -> u32 { 8 / n }\nconst X: u32 = f(0);",
    ],
)
def test_a_call_without_a_value_stays_a_call(tmp_path, item):
    assert "X = f(" in _translated(tmp_path, item)
