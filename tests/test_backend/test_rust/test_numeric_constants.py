"""The values of Rust's constants of the number types: ``f32::MAX``, ``core::f32::consts::PI``, ``Vec3::INFINITY``.

The cases translate to CUDA, which runs here as C++.
"""

import math

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
use spirv_std::glam::*;
use spirv_std::spirv;
%s
#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let x = fin[0];
    %s
    outp[0] = r;
}
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { probe(fin, outp); }
"""
MAX = 3.4028234663852886e38

VALUES = {
    "f32::MAX": MAX,
    "f32::MIN": -MAX,
    "f32::MIN_POSITIVE": 2.0**-126,
    "f32::EPSILON": 2.0**-23,
    "f32::INFINITY": math.inf,
    "f32::NEG_INFINITY": -math.inf,
    "f32::NAN": math.nan,
    "core::f32::MAX": MAX,
    "std::f32::consts::PI": math.pi,
    "core::f32::consts::E": math.e,
    "core::f32::consts::FRAC_1_PI": 1 / math.pi,
    "core::f32::consts::FRAC_1_SQRT_2": 1 / math.sqrt(2),
    "core::f32::consts::FRAC_2_PI": 2 / math.pi,
    "core::f32::consts::FRAC_2_SQRT_PI": 2 / math.sqrt(math.pi),
    "core::f32::consts::FRAC_PI_2": math.pi / 2,
    "core::f32::consts::FRAC_PI_3": math.pi / 3,
    "core::f32::consts::FRAC_PI_4": math.pi / 4,
    "core::f32::consts::FRAC_PI_6": math.pi / 6,
    "core::f32::consts::FRAC_PI_8": math.pi / 8,
    "core::f32::consts::LN_10": math.log(10),
    "core::f32::consts::LN_2": math.log(2),
    "core::f32::consts::LOG10_2": math.log10(2),
    "core::f32::consts::LOG10_E": math.log10(math.e),
    "core::f32::consts::LOG2_10": math.log2(10),
    "core::f32::consts::LOG2_E": math.log2(math.e),
    "core::f32::consts::PI": math.pi,
    "core::f32::consts::SQRT_2": math.sqrt(2),
    "core::f32::consts::TAU": math.tau,
    "x / f32::INFINITY": 0.0,
    "1.0 / f32::NEG_INFINITY": 0.0,
    "x.min(f32::MAX)": 3.0,
    "x.clamp(f32::MIN, 2.0)": 2.0,
    "if x < f32::INFINITY { 1.0 } else { 2.0 }": 1.0,
    "(i32::MIN / 2) as f32": -(2.0**30),
    "usize::MAX as f32": 2.0**32,
    "isize::MIN as f32": -(2.0**31),
    "Vec3::MAX.y": MAX,
    "Vec2::MIN.x": -MAX,
    "Vec4::INFINITY.w": math.inf,
    "Vec3A::NEG_INFINITY.x": -math.inf,
    "Vec2::NAN.y": math.nan,
    "IVec2::MIN.y as f32": -(2.0**31),
    "UVec3::MAX.z as f32": 2.0**32,
}

# (the import, the expression)
IMPORTS = {
    "constant": ("use core::f32::consts::PI;", "PI"),
    "renamed constant": ("use core::f32::consts::PI as HALF_TURN;", "HALF_TURN"),
    "module": ("use core::f32::consts;", "consts::PI"),
    "renamed module": ("use std::f32::consts as c;", "c::PI"),
    "f32": ("use std::f32;", "f32::consts::PI"),
    "glob": ("use core::f32::consts::*;", "PI"),
    "group": ("use core::f32::{self, consts::{PI as P, TAU}};", "TAU - P"),
    "group with the module": ("use core::f32::consts::{self, PI};", "consts::TAU - PI"),
    "group with the renamed module": (
        "use core::f32::consts::{self as c, PI};",
        "c::TAU - PI",
    ),
    "module in a group": ("use core::{f32::consts, mem};", "consts::PI"),
    "outer group": ("use core::{f32::consts::PI, mem};", "PI"),
}


def translate(tmp_path, items, body, backend):
    source = tmp_path / "probe.rs"
    source.write_text(PROGRAM % (items, body), encoding="utf-8")
    return crosstl.translate(
        str(source), source_backend="rust", backend=backend, format_output=False
    )


def run(tmp_path, items, body):
    output = translate(tmp_path, items, body, "cuda") + CALLER
    return run_on_host(tmp_path, output, {"fin": [3.0], "outp": [9.0]})["outp"][0]


@pytest.mark.parametrize("expression, value", VALUES.items(), ids=VALUES)
def test_constant_value(tmp_path, expression, value):
    result = run(tmp_path, "", f"let r = {expression};")
    assert result == pytest.approx(value, rel=1e-7, nan_ok=True)


@pytest.mark.parametrize("items, expression", IMPORTS.values(), ids=IMPORTS)
def test_imported_constant(tmp_path, items, expression):
    result = run(tmp_path, items, f"let r = {expression};")
    assert result == pytest.approx(math.pi, rel=1e-7)


PI = 3.1415927
# (the import, the statements that set r, the value of r)
HIDDEN = {
    "global": (
        "use core::f32::consts::*;\nconst TAU: f32 = 6.0;",
        "let r = TAU;",
        6.0,
    ),
    "local": (
        "use core::f32::consts::PI;",
        "const PI: f32 = 3.0;\nlet r = PI;",
        3.0,
    ),
    "local, glob import": (
        "use core::f32::consts::*;",
        "const PI: f32 = 3.0;\nlet r = PI;",
        3.0,
    ),
    "value of a block": (
        "use core::f32::consts::PI;",
        "let r = { const PI: f32 = 3.0; PI + 1.0 };",
        4.0,
    ),
    "after the block": (
        "use core::f32::consts::PI;",
        "let mut r = 0.0;\nif x > 1.0 { const PI: f32 = 3.0; r = PI; }\nr += PI;",
        3.0 + PI,
    ),
    "above its declaration": (
        "use core::f32::consts::PI;",
        "let r = PI;\nconst PI: f32 = 3.0;",
        3.0,
    ),
    "above its declaration in the value of a block": (
        "use core::f32::consts::PI;",
        "let r = { let z = PI; const PI: f32 = 3.0; z };",
        3.0,
    ),
    "above its declaration, then after the block": (
        "use core::f32::consts::PI;",
        "let mut r = 0.0;\nif x > 1.0 { r = PI; const PI: f32 = 3.0; }\nr += PI;",
        3.0 + PI,
    ),
    "in the value of a constant above it": (
        "use core::f32::consts::PI;",
        "let r = NEXT;\nconst NEXT: f32 = PI + 1.0;\nconst PI: f32 = 3.0;",
        4.0,
    ),
    "static": (
        "use core::f32::consts::PI;",
        "let r = PI;\nstatic PI: f32 = 3.0;",
        3.0,
    ),
    "in the value of a block above it": (
        "use core::f32::consts::PI;",
        "let r = { PI };\nconst PI: f32 = 3.0;",
        3.0,
    ),
    "one for each block": (
        "use core::f32::consts::PI;",
        "let r = { const PI: f32 = 3.0; PI } + { const PI: f32 = 4.0; PI } + PI;",
        7.0 + PI,
    ),
    "of another type": (
        "use core::f32::consts::PI;",
        "let q = { const PI: i32 = 7; PI };\nlet r = (q / 2) as f32;",
        3.0,
    ),
}


@pytest.mark.parametrize("items, body, value", HIDDEN.values(), ids=HIDDEN)
def test_a_constant_of_the_program_hides_an_imported_one(tmp_path, items, body, value):
    assert run(tmp_path, items, body) == pytest.approx(value, rel=1e-7)


# (the items of the program, the statements that set r, the value of r)
OF_A_BLOCK = {
    "global behind it": (
        "const K: f32 = 5.0;",
        "let r = { const K: f32 = 3.0; K } + K;",
        8.0,
    ),
    "around it": (
        "",
        "const K: f32 = 1.0;\nlet r = { const K: f32 = 3.0; K } + K;",
        4.0,
    ),
    "arguments": (
        "fn less(a: f32, b: f32) -> f32 { a - b }",
        "let r = less({ const K: f32 = 3.0; K }, { const K: f32 = 4.0; K });",
        -1.0,
    ),
    "array": (
        "",
        "let r = { const A: [f32; 2] = [1.0, 2.0]; A[1] } + { const A: [f32; 2] = [3.0, 4.0]; A[1] };",
        6.0,
    ),
    "array length": (
        "",
        "let r = { const N: usize = 2; let a: [f32; N] = [x; N]; a[N - 1] }"
        " + { const N: usize = 4; let a: [f32; N * 2] = [2.0; N * 2]; a[N + 3] };",
        5.0,
    ),
    "pattern": (
        "",
        "let q = { const K: i32 = 4; K };\n"
        "let r = { const K: i32 = 3; match x as i32 { K => 1.0, _ => q as f32 } };",
        1.0,
    ),
}


@pytest.mark.parametrize("items, body, value", OF_A_BLOCK.values(), ids=OF_A_BLOCK)
def test_each_block_has_its_own_constant(tmp_path, items, body, value):
    assert run(tmp_path, items, body) == pytest.approx(value, rel=1e-7)


def test_an_array_length_above_its_declaration(tmp_path):
    items = "const fn twice(n: usize) -> usize { n * 2 }"
    body = "let a = [x; N];\nlet r = a[N - 1] + N as f32;\nconst N: usize = twice(M);\nconst M: usize = 2;"
    assert run(tmp_path, items, body) == 7.0


def test_the_module_does_not_hide_one_of_the_program(tmp_path):
    items = "use core::f32::consts as c;\nmod consts { pub const PI: f32 = 2.0; }"
    result = run(tmp_path, items, "let r = consts::PI + c::PI;")
    assert result == pytest.approx(2.0 + PI, rel=1e-7)


def test_a_program_that_declares_infinity(tmp_path):
    items = "const INFINITY: f32 = 5.0;"
    output = translate(tmp_path, items, "let r = f32::INFINITY + INFINITY;", "crossgl")
    assert "(uintBitsToFloat(0x7f800000u) + INFINITY)" in output


@pytest.mark.parametrize("name", ("i32::MIN", "isize::MIN"))
def test_the_smallest_int_is_an_int(tmp_path, name):
    output = translate(tmp_path, "", f"let m = {name};\nlet r = m as f32;", "opengl")
    assert "int m = ((-2147483647) - 1);" in output
    assert "int64" not in output
