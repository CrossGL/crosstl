"""``match`` statements and enumerations whose variants carry data, in WGSL, SPIR-V, Slang and OpenCL C output."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

DECLARATIONS = """
    enum Op { Add, Mul }
    enum Shape { Circle(float), Rect { w: float, h: float }, Tagged(vec2, Op), Empty }
    generic<T, E> struct Result { enum ResultType { Ok(T), Err(E) } ResultType variant; }
    RWStructuredBuffer<float> results;
"""
SHADER = """shader Probe {{
{declarations}
{functions}
    compute {{ layout(local_size_x = 1) in; void main() {{ {body} }} }}
}}
"""


def _wgsl(tmp_path, functions="", body="", declarations=DECLARATIONS):
    path = tmp_path / "probe.cgl"
    path.write_text(
        SHADER.format(declarations=declarations, functions=functions, body=body),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    if shutil.which("naga"):
        output = tmp_path / "probe.wgsl"
        output.write_text(code, encoding="utf-8")
        checked = subprocess.run(
            ["naga", str(output)], capture_output=True, text=True, check=False
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr + code
    return re.sub(r"\s+", " ", code)


def test_enumeration_with_data_is_a_structure(tmp_path):
    code = _wgsl(
        tmp_path,
        body="let s = Shape::Rect { h: 2.0, w: 3.0 }; let e = Shape::Empty; "
        "if (s == Shape::Empty) { results[0] = 1.0; }",
    )
    assert (
        "struct Shape { variant: i32, Circle_0: f32, Rect_w: f32, Rect_h: f32, "
        "Tagged_0: vec2<f32>, Tagged_1: i32, };" in code
    )
    assert "Shape(Shape_Rect, f32(), 3.0, 2.0, vec2<f32>(), i32())" in code
    assert "if ((s.variant == Shape_Empty))" in code


def test_match_on_variants_binds_their_data(tmp_path):
    code = _wgsl(
        tmp_path,
        """
        fn area(s: Shape) -> f32 {
            match s {
                Shape::Circle(r) if r > 1.0 => r * 3.0,
                Shape::Circle(r) => r,
                Shape::Rect { w, h } => { let q = w * h; q + 1.0 },
                Shape::Tagged(v, Op::Mul) => v.x * v.y,
                _ => 0.0
            }
        }
        """,
        "results[0] = area(Shape::Tagged(vec2(1.0), Op::Add));",
    )
    # The guard is part of the condition, so a circle it rejects reaches the next arm.
    assert "if (((s.variant == Shape_Circle) && (s.Circle_0 > 1.0)))" in code
    assert (
        "else if ((s.variant == Shape_Circle)) { let r: f32 = s.Circle_0; return r; }"
        in code
    )
    assert "let w: f32 = s.Rect_w; let h: f32 = s.Rect_h;" in code
    assert "((s.variant == Shape_Tagged) && (s.Tagged_1 == Op_Mul))" in code


def test_last_arm_of_a_match_on_every_variant_has_no_condition(tmp_path):
    code = _wgsl(
        tmp_path,
        "fn pick(o: Op) -> f32 { match o { Op::Add => 1.0, Op::Mul => 2.0 } }",
        "results[0] = pick(Op::Mul);",
    )
    assert "if ((o == Op_Add)) { return 1.0; } else { return 2.0; }" in code


def test_match_on_numbers_as_a_value(tmp_path):
    code = _wgsl(
        tmp_path,
        "fn f(uint a) -> f32 { return match a { 0u => 1.0, n => float(n) }; }",
        "let k = match true { true => 1.5, false => 2.5 }; float j; "
        "j = match 3 { 3 => k, _ => 0.0 }; results[0] = f(7u) + j;",
    )
    assert "else { let n: u32 = a; return f32(n); }" in code
    assert "var k: f32;" in code and "k = 1.5;" in code
    assert "j = k;" in code


def test_subject_is_evaluated_once_and_kept_from_the_names_of_the_pattern(tmp_path):
    code = _wgsl(
        tmp_path,
        "fn f(s: Shape) -> f32 { match s { Shape::Rect { w: s, h } => s - h, _ => 0.0 } } "
        "fn g() -> Shape { return Shape::Circle(2.0); }",
        "match g() { Shape::Circle(r) => { results[0] = r; }, _ => { results[1] = f(g()); } }",
    )
    assert (
        "let s: f32 = _crosstl_match_subject_0.Rect_w; "
        "let h: f32 = _crosstl_match_subject_0.Rect_h;" in code
    )
    assert code.count("= g();") == 1


def test_generic_enumeration_takes_its_types_from_where_the_value_goes(tmp_path):
    code = _wgsl(
        tmp_path,
        """
        fn safe(a: f32, b: f32) -> Result<f32, i32> {
            if (b == 0.0) { return Result::Err(3); }
            return Result::Ok(a / b);
        }
        generic<T> fn wrap(a: T) -> Result<T, uint> { Result::Ok(a) }
        """,
        "match safe(1.0, 2.0) { Result::Ok(v) => { results[0] = v; }, Result::Err(e) => { results[0] = float(e); } } "
        "let w = wrap<vec2>(vec2(1.0)); match w { Result::Ok(v) => { results[1] = v.y; }, _ => {} }",
    )
    assert "return Result_f32_i32(Result_Err, f32(0), 3);" in code
    # Only the specialized function names this structure.
    assert (
        "struct Result_vec2_float_uint { variant: i32, Ok_0: vec2<f32>, Err_0: u32, };"
        in code
    )


def test_value_whose_type_arguments_are_unknown_is_refused(tmp_path):
    with pytest.raises(
        ValueError, match="type argument E cannot be told from its use"
    ) as refused:
        _wgsl(tmp_path, body="let r = Result::Ok(1.0);")
    assert refused.value.code == "project.translate.wgsl-match-unsupported"


def test_match_inside_an_expression_moves_into_a_variable(tmp_path):
    code = _wgsl(tmp_path, body="results[0] = 1.0 + (match 3 { 3 => 1.0, _ => 0.0 });")
    assert "results[0] = (1.0 + match_value);" in code


def test_generic_enumeration_without_a_structure_around_it(tmp_path):
    code = _wgsl(
        tmp_path,
        "generic<T> enum Maybe { Just(T), Nothing } "
        "fn f(a: uint) -> Maybe<uint> { if (a > 1u) { return Maybe::Just(a); } return Maybe::Nothing; }",
        "match f(3u) { Maybe::Just(v) => { results[0] = float(v); }, Maybe::Nothing => {} }",
    )
    assert "struct Maybe_u32 { variant: i32, Just_0: u32, };" in code


def test_builtin_option(tmp_path):
    code = _wgsl(
        tmp_path,
        "fn find(a: int) -> Option<float> { if (a > 2) { return Some(1.5); } return None; }",
        "Option<float> o = find(3); if (is_Some(o)) { results[1] = unwrap_Some(o); } "
        "match o { Some(x) => { results[0] = x; }, None => { results[0] = 2.0; } }",
    )
    assert code.count("struct Option_f32 {") == 1
    assert "let x: f32 = o.Some_0; results[0] = x; } else { results[0] = 2.0; }" in code


def test_numeric_trait_methods_are_operators(tmp_path):
    code = _wgsl(
        tmp_path,
        "trait Numeric { fn mul(self, other: Self) -> Self; fn one() -> Self; } "
        "generic<T: Numeric> struct Pair { T a; T b; } "
        "generic<T: Numeric> fn swap(p: Pair<T>) -> Pair<T> { Pair { a: p.b.mul(T::one()), b: p.a } }",
        "let p = swap(Pair { a: 1.0, b: 2.0 }); results[0] = p.a;",
    )
    assert "return Pair_float((p.b * f32(1)), p.a);" in code


def test_trait_declares_nothing(tmp_path):
    code = _wgsl(
        tmp_path,
        body="results[0] = 1.0;",
        declarations=DECLARATIONS + "    trait Numeric { fn zero() -> Self; }\n",
    )
    assert "Numeric" not in code


PROGRAM = (
    """
    enum Item { Pair { from: uvec2, weights: float[2] }, Mix(vec2, Op), None_ }
    trait Numeric { fn mul(self, other: Self) -> Self; fn one() -> Self; }
    generic<T: Numeric> struct Two { T a; T b; }
    generic<T: Numeric> fn swap(p: Two<T>) -> Two<T> { Two { a: p.b.mul(T::one()), b: p.a } }
    generic<T> fn wrap(a: T, ok: bool) -> Result<T, int> { if (!ok) { return Result::Err(3); } Result::Ok(a) }
    fn find(a: int) -> Option<float> { if (a > 2) { return Some(1.5); } return None; }
    fn weigh(i: Item) -> f32 {
        match i {
            Item::Pair { from, weights } => float(from.x) + weights[1],
            Item::Mix(v, Op::Mul) if v.x > 1.0 => v.y,
            _ => 0.0
        }
    }
    """,
    """
    let s = Shape::Empty;
    if (s == Shape::Empty) { results[0] = 1.0; }
    let p = swap(Two { a: 1.0, b: 2.0 });
    let v = swap(Two { a: vec2(1.0), b: vec2(2.0) });
    results[1] = p.a + v.b.y;
    match wrap(vec2(1.0), true) { Result::Ok(w) => { results[2] = w.y; }, Result::Err(e) => { results[2] = float(e); } }
    let o = find(3);
    let k = match o { Some(x) => x, None => 0.0 };
    if (is_Some(o)) { results[3] = k + unwrap_Some(o); }
    results[4] = weigh(Item::Mix(vec2(2.0), Op::Mul)) + weigh(Item::None_);
    """,
)


def _compiled(tmp_path, target, suffix, commands):
    path = tmp_path / "program.cgl"
    path.write_text(
        SHADER.format(declarations=DECLARATIONS, functions=PROGRAM[0], body=PROGRAM[1]),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    output, module = tmp_path / f"program.{suffix}", tmp_path / "program.spv"
    output.write_text(code, encoding="utf-8")
    for command in commands:
        if not shutil.which(command[0]):
            break
        checked = subprocess.run(
            [str({"IN": output, "OUT": module}.get(word, word)) for word in command],
            capture_output=True,
            text=True,
            check=False,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr + code
    return code


def test_program_in_spirv(tmp_path):
    code = _compiled(
        tmp_path,
        "vulkan",
        "spvasm",
        [["spirv-as", "IN", "-o", "OUT"], ["spirv-val", "OUT"]],
    )
    for name in ("Result_vec2_float_int", "Option_float", "Two_float"):
        assert f'"{name}' in code


def test_program_in_slang(tmp_path):
    code = _compiled(
        tmp_path,
        "slang",
        "slang",
        [["slangc", "IN", "-target", "spirv", "-o", "OUT"]],
    )
    assert "struct Result_vec2_float_int" in code and "struct Option_float" in code
    assert "if (s.variant == Shape_Empty)" in code
    # A guard is part of the condition, and the last arm of a match with a value has none.
    assert "i.Mix_0.x > 1.0" in code


def test_program_in_wgsl(tmp_path):
    code = _compiled(tmp_path, "wgsl", "wgsl", [["naga", "IN"]])
    assert "struct Result_vec2_float_int {" in code


# The value of each item for ``k`` from 0 to 5.
ENUMERATION_VALUES = [1.5, 6.0, 12.0, 14.0, 19.0, 110.0, 8.0]
ENUMERATIONS = """shader Shapes {
    enum Shape { Circle(float), Box { size: vec2, layers: int }, Empty }
    enum Holder { Full(Shape), None }
    struct Item { Shape shape; float weight; }
    float area(Shape s) {
        return match s {
            Shape::Circle(r) if r > 3.0 => 100.0,
            Shape::Circle(r) => r * r,
            Shape::Box { size, layers } => size.x * size.y * float(layers),
            Shape::Empty => 0.5
        };
    }
    float inner(Holder h) {
        return match h {
            Holder::Full(Shape::Circle(x)) => x,
            Holder::Full(Shape::Box { size, .. }) => size.y,
            _ => 7.0
        };
    }
    Shape pick(int k) {
        if (k == 0) { return Shape::Empty; }
        if (k < 3) { return Shape::Box { size: vec2(float(k), 2.0), layers: 3 }; }
        return Shape::Circle(float(k - 1));
    }
    compute {
        layout(local_size_x = 7) in;
        RWStructuredBuffer<float> o @binding(0);
        void main() {
            int k = int(gl_GlobalInvocationID.x);
            if (k == 6) {
                o[k] = inner(Holder::Full(Shape::Circle(1.0))) + inner(Holder::None);
                return;
            }
            Item item = {};
            item.shape = pick(k);
            if (item.shape == Shape::Empty) { item.weight = 1.0; }
            match item.shape { Shape::Circle(_) => { item.weight += 10.0; } _ => { } }
            o[k] = area(item.shape) + item.weight;
        }
    }
}"""


@pytest.mark.parametrize(
    "backend, language", (("wgsl", "wgsl"), ("vulkan", "spirv"), ("slang", "slang"))
)
def test_values_of_enumerations_with_data(tmp_path, backend, language):
    path = tmp_path / "shapes.cgl"
    path.write_text(ENUMERATIONS, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if not (validators.available(language) and validators.command("spirv-as")):
        pytest.skip(f"no {language} compiler is installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(execution.as_spirv(language, code), encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    (results,) = run_compute(tmp_path, binary, [("f", [0.0] * 7)])
    assert results == ENUMERATION_VALUES


def test_opencl_enumerations_with_data(tmp_path):
    path = tmp_path / "shapes.cgl"
    path.write_text(ENUMERATIONS, encoding="utf-8")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "return (Shape){Shape_Empty, 0.0f, ((float2)(0.0f)), 0};" in code
    assert "Item item = {0};" in code
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code)
        assert verdict.accepted, verdict.log
