"""glam's vectors from arrays: ``From<[f32; 4]> for Vec4``, ``from_array`` and ``from_slice``.

An array taken from a vector, ``v.to_array()``, or from a matrix column, as in #5430's
``Vec4::from(m.to_cols_array_2d()[0])``, is read as that vector. The cases translate to CUDA, which runs here as C++.
"""

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
use spirv_std::glam::*;
use spirv_std::spirv;

fn vector(row: &[f32; 4]) -> Vec4 {
    Vec4::from(*row)
}

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let a = [fin[0], fin[1], fin[2], fin[3]];
    let v = Vec4::new(fin[0], fin[1], fin[2], fin[3]);
    let nested = [[fin[4], fin[5], fin[6], fin[7]], [fin[0], fin[1], fin[2], fin[3]]];
    let m = Mat4::from_cols(v, Vec4::splat(5.0), Vec4::splat(6.0), Vec4::splat(7.0));
    let m3 = Mat3::from_cols(Vec3::ONE, Vec3::new(fin[1], fin[2], fin[3]), Vec3::ZERO);
    let ints: [i32; 2] = [8, 9];
    let r = %s;
    outp[0] = r.x;
    outp[1] = r.y;
    outp[2] = r.z;
    outp[3] = r.w;
}
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { probe(fin, outp); }
"""

# (expression, the first four floats of the result for fin = 1, 2, .. 8)
CASES = {
    "column": ("Vec4::from(m.to_cols_array_2d()[0])", [1, 2, 3, 4]),
    "column of three": (
        "Vec3::from(m3.to_cols_array_2d()[1]).extend(0.5)",
        [2, 3, 4, 0.5],
    ),
    "from_array of a column": (
        "Vec4::from_array(m.to_cols_array_2d()[2])",
        [6, 6, 6, 6],
    ),
    "from_slice of a column": (
        "Vec4::from_slice(&m.to_cols_array_2d()[0])",
        [1, 2, 3, 4],
    ),
    "row": ("Vec4::from(m.to_rows_array_2d()[1])", [2, 5, 6, 7]),
    "named array": ("Vec4::from(a)", [1, 2, 3, 4]),
    "array in an array": ("Vec4::from(nested[0])", [5, 6, 7, 8]),
    "array behind a reference": ("vector(&a)", [1, 2, 3, 4]),
    "vector as an array": ("Vec4::from(v.to_array())", [1, 2, 3, 4]),
    "from_array of a vector as an array": (
        "Vec4::from_array(v.to_array())",
        [1, 2, 3, 4],
    ),
    "integers": ("IVec2::from(ints).as_vec2().extend(0.0).extend(1.0)", [8, 9, 0, 1]),
}


def translate(tmp_path, expression, backend):
    source = tmp_path / "probe.rs"
    source.write_text(PROGRAM % expression, encoding="utf-8")
    return crosstl.translate(
        str(source), source_backend="rust", backend=backend, format_output=False
    )


@pytest.mark.parametrize("expression, result", CASES.values(), ids=CASES)
def test_vector_from_array(tmp_path, expression, result):
    output = translate(tmp_path, expression, "cuda") + CALLER
    values = {"fin": [1, 2, 3, 4, 5, 6, 7, 8], "outp": [0, 0, 0, 0]}
    assert run_on_host(tmp_path, output, values)["outp"] == result


def test_column_is_read_as_a_vector(tmp_path):
    output = translate(tmp_path, "Vec4::from(m.to_cols_array_2d()[0])", "crossgl")
    assert "r = vec4(m[0]);" in output


@pytest.mark.parametrize(
    "expression, vector",
    [
        ("Vec4::from([1.0, 2.0, 3.0, 4.0])", "vec4(1.0, 2.0, 3.0, 4.0)"),
        ("Vec4::from((1.0, 2.0, 3.0, 4.0))", "vec4(1.0, 2.0, 3.0, 4.0)"),
        ("Vec4::from(v)", "vec4(v)"),
    ],
)
def test_other_sources_keep_their_translation(tmp_path, expression, vector):
    assert f"r = {vector};" in translate(tmp_path, expression, "crossgl")


def test_slice_of_a_longer_array_is_refused(tmp_path):
    # ``from_slice`` reads the first two of the four elements.
    with pytest.raises(RustImportRefused, match="'from_slice' with an operand"):
        translate(
            tmp_path,
            "Vec2::from_slice(&v.to_array()).extend(0.0).extend(0.0)",
            "crossgl",
        )


def test_array_that_would_be_read_repeatedly_is_refused(tmp_path):
    with pytest.raises(RustImportRefused, match="'from' with an operand"):
        translate(tmp_path, "Vec4::from({ let b = a; b })", "crossgl")
