"""The constants, constructors and methods of glam's ``DVec2``, ``DVec3`` and ``DVec4`` in Rust input.

The tables of vector types listed ``vec``, ``ivec``, ``uvec`` and ``bvec`` but not ``dvec``, so ``DVec3::ZERO`` or
``a.length_squared()`` stayed Rust text in the output. The values are checked by running the CUDA output as host C++.
"""

import math

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let a = DVec3::new(fin[0] as f64, fin[1] as f64, fin[2] as f64);
    let b = DVec3::new(fin[3] as f64, fin[4] as f64, fin[5] as f64);
    let c = DVec2::new(fin[0] as f64, fin[1] as f64);
    let r = %s;
%s
}
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { probe(fin, outp); }
"""
A = (1.0, 2.0, -2.0)
B = (4.0, 6.0, -14.0)
VECTORS = {
    "DVec3::ZERO": (0.0, 0.0, 0.0),
    "DVec3::ONE": (1.0, 1.0, 1.0),
    "DVec2::NEG_ONE": (-1.0, -1.0),
    "DVec2::Y": (0.0, 1.0),
    "DVec3::NEG_Z": (0.0, 0.0, -1.0),
    "DVec4::W": (0.0, 0.0, 0.0, 1.0),
    "DVec3::splat(fin[1] as f64)": (2.0, 2.0, 2.0),
    "DVec3::from((1.0, 2.0, 3.0))": (1.0, 2.0, 3.0),
    "c.extend(5.0)": (1.0, 2.0, 5.0),
    "a.extend(5.0)": (1.0, 2.0, -2.0, 5.0),
    "b.truncate()": (4.0, 6.0),
    "a.normalize_or_zero()": tuple(x / 3.0 for x in A),
    "(a - a).normalize_or_zero()": (0.0, 0.0, 0.0),
    "a.clamp(DVec3::ZERO, DVec3::ONE)": (1.0, 1.0, 0.0),
}
SCALARS = {
    "a.length_squared()": 9.0,
    "a.length_recip()": 1.0 / 3.0,
    "a.max_element()": 2.0,
    "a.min_element()": -2.0,
    "a.distance(b)": math.dist(A, B),
    "a.distance_squared(b)": math.dist(A, B) ** 2,
}


def translate(tmp_path, expression, stores, backend):
    source = tmp_path / "double.rs"
    source.write_text(PROGRAM % (expression, stores), encoding="utf-8")
    return crosstl.translate(
        str(source), source_backend="rust", backend=backend, format_output=False
    )


def run(tmp_path, expression, stores, count):
    output = translate(tmp_path, expression, stores, "cuda")
    buffers = {"fin": [*A, *B], "outp": [99.0] * count}
    return run_on_host(tmp_path, output + CALLER, buffers)["outp"]


@pytest.mark.parametrize("expression", VECTORS)
def test_vector_values(tmp_path, expression):
    expected = VECTORS[expression]
    stores = "\n".join(
        f"    outp[{index}] = r.{'xyzw'[index]} as f32;"
        for index in range(len(expected))
    )
    values = run(tmp_path, expression, stores, len(expected))
    assert values == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("expression", SCALARS)
def test_scalar_values(tmp_path, expression):
    (value,) = run(tmp_path, expression, "    outp[0] = r as f32;", 1)
    assert value == pytest.approx(SCALARS[expression], rel=1e-6)


def test_reflect_and_refract_are_the_functions_of_glsl(tmp_path):
    for expression in ("a.reflect(b)", "a.refract(b, 1.5)"):
        output = translate(tmp_path, expression, "    outp[0] = r.x as f32;", "crossgl")
        name = expression[2:].partition("(")[0]
        assert f"{name}(a, b" in output


def test_a_byte_buffer_does_not_load_doubles_as_32_bit_words(tmp_path):
    """``buffer_load2`` reads two 32-bit words, which is not a ``DVec2``."""
    source = tmp_path / "bytes.rs"
    source.write_text(
        """
        use spirv_std::byte_addressable_buffer::ByteAddressableBuffer;
        use spirv_std::glam::{DVec2, Vec2};

        fn reads(raw: &ByteAddressableBuffer<&[u32]>) {
            unsafe {
                let single = raw.load::<Vec2>(0);
                let double = raw.load::<DVec2>(8);
            }
        }
        """,
        encoding="utf-8",
    )
    output = crosstl.translate(
        str(source), source_backend="rust", backend="crossgl", format_output=False
    )
    assert "buffer_load2(raw, 0)" in output
    assert "buffer_load2(raw, 8)" not in output
