"""Default trait calls have a type supplied by their use, including inside a returned block."""

from pathlib import Path

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tests.test_backend.test_rust.test_rust_input_round_trip import translate

_SEEDS = Path(__file__).parents[2] / "conformance" / "fuzz" / "seeds"


@pytest.mark.parametrize("seed", ("SimpleShader", "ArrayTest", "PerlinNoise"))
def test_vertex_and_fragment_outputs_start_with_derived_values(seed):
    source = (_SEEDS / f"{seed}.rs").read_text(encoding="utf-8")
    code = translate(source, "wgsl")
    assert "Default::default" not in code and "mem::zeroed" not in code
    assert "var output: VertexOutput = VertexOutput(" in code
    assert "var output: FragmentOutput = FragmentOutput(" in code
    if seed == "ArrayTest":
        assert "vec3<f32>(0.0, 0.0, 0.0)" in code


@pytest.mark.parametrize(
    "path", ("Default", "core::default::Default", "std::default::Default")
)
def test_default_of_a_returned_value(path):
    source = """
#[derive(Default)]
struct Settings { point: f32, enabled: bool }
fn make() -> Settings { TRAIT::default() }
"""
    assert "return Settings(0.0, false);" in translate(
        source.replace("TRAIT", path), "cgl"
    )


def test_derived_field_uses_its_own_trait_implementation():
    source = """
struct Scale { n: u32 }
impl Default for Scale { fn default() -> Self { Self { n: 7 } } }
#[derive(Default)]
struct Params { scale: Scale, gain: f32 }
fn make() -> Params { Default::default() }
"""
    assert "return Params(Scale_default(), 0.0);" in translate(source, "cgl")


def test_inherent_method_does_not_replace_the_trait():
    source = """
#[derive(Default)]
struct Factor { n: u32 }
impl Factor { fn default() -> Self { Self { n: 7 } } }
fn from_trait() -> Factor { Default::default() }
fn from_method() -> Factor { Factor::default() }
"""
    code = translate(source, "cgl")
    assert "return Factor(0u);" in code
    assert "return Factor_default();" in code


def test_user_type_named_default_keeps_its_method():
    source = """
struct Default { x: u32 }
impl Default { fn default() -> u32 { 13 } }
fn value() -> u32 { Default::default() }
"""
    assert "return Default_default();" in translate(source, "cgl")


def test_defaults_and_all_zero_bits_are_distinct_for_rotations():
    source = """
use spirv_std::glam::*;
fn rotation() -> Quat { Default::default() }
fn cleared() -> Quat { unsafe { core::mem::zeroed() } }
"""
    code = translate(source, "cgl")
    assert "return vec4(0.0, 0.0, 0.0, 1.0);" in code
    assert "return vec4(0.0, 0.0, 0.0, 0.0);" in code


_KERNEL = """
#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[derive(Default)]
struct Params { offset: Vec4, rotation: Quat }
struct Gain { n: f32 }
impl Default for Gain {
    fn default() -> Self { Self { n: 7.0 } }
}
fn gain() -> Gain { Default::default() }

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outp: &mut [Vec4],
) {
    let p: Params = Default::default();
    let g = gain();
    outp[0] = p.offset;
    outp[1] = Vec4::new(p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w);
    outp[2] = Vec4::new(g.n, g.n, g.n, g.n);
}
"""


@pytest.mark.parametrize("target", ("native", *VALUE_TARGETS))
def test_derived_and_manual_buffer_values(tmp_path, target):
    buffers = [("f", [33.0] * 16)]
    if target == "native":
        result = run_code(tmp_path, "rust", _KERNEL, buffers, 1)
    else:
        result = kernel_values(tmp_path, _KERNEL, target, buffers, 1, ".rs")
    assert result == [[0.0] * 7 + [1.0] + [7.0] * 4 + [33.0] * 4]


def test_context_does_not_invent_a_struct_default_or_discard_arguments():
    source = """
struct Item { x: u32 }
fn missing() -> Item { Default::default() }
fn other() -> u32 { other::Default::default() }
fn argument() -> u32 { Default::default(15) }
"""
    code = translate(source, "cgl")
    assert "Item(0u)" not in code
    assert "return Default::default();" in code
    assert "return other::Default::default();" in code
    assert "return Default::default(15);" in code


def test_default_as_an_argument_and_in_return_branches():
    source = """
#[derive(Default)]
struct Origin { t: f32 }
fn read_origin(o: Origin) -> f32 { o.t }
fn one() -> f32 { read_origin(Default::default()) }
fn two(b: bool) -> Origin {
    if b { Default::default() } else { Origin { t: 8.0 } }
}
"""
    code = translate(source, "cgl")
    assert "read_origin(Origin(0.0))" in code
    assert code.count("Origin(0.0)") == 2


@pytest.mark.parametrize("order", ["inherent", "trait"])
def test_manual_default_and_inherent_default_have_distinct_names(order):
    source = "struct Weight { value: u32 }\n"
    methods = [
        "impl Weight { fn default() -> Self { Self { value: 11 } } }",
        "impl Default for Weight { fn default() -> Self { Self { value: 17 } } }",
    ]
    source += "\n".join(methods if order == "inherent" else reversed(methods))
    source += """
fn Weight_trait_default() -> u32 { 33 }
fn method() -> Weight { Weight::default() }
fn manual() -> Weight { Default::default() }
fn qualified() -> Weight { <Weight as Default>::default() }
"""
    code = translate(source, "cgl")
    assert code.count("Weight Weight_default()") == 1
    assert "return Weight_default();" in code
    assert "uint Weight_trait_default()" in code
    assert code.count("return Weight_trait_default_2();") == 2


def test_explicit_trait_uses_the_derived_value():
    source = """
#[derive(Default)]
struct Weight { value: u32 }
impl Weight { fn default() -> Self { Self { value: 13 } } }
fn manual() -> Weight { <Weight as Default>::default() }
fn method() -> Weight { Weight::default() }
"""
    code = translate(source, "cgl")
    assert "return Weight(0u);" in code
    assert "return Weight_default();" in code


@pytest.mark.parametrize("target", ("native", *VALUE_TARGETS))
def test_overlapping_trait_and_method_values(tmp_path, target):
    kernel = """
#![no_std]
use spirv_std::spirv;
struct Weight { value: u32 }
impl Weight {
    fn default() -> Self { Self { value: 11 } }
}
impl Default for Weight {
    fn default() -> Self { Self { value: 17 } }
}

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outp: &mut [u32],
) {
    let normal: Weight = Default::default();
    let qualified = <Weight as Default>::default();
    let inherent = Weight::default();
    outp[0] = normal.value;
    outp[1] = qualified.value;
    outp[2] = inherent.value;
}
"""
    buffers = [("I", [67] * 4)]
    if target == "native":
        result = run_code(tmp_path, "rust", kernel, buffers, 1)
    else:
        result = kernel_values(tmp_path, kernel, target, buffers, 1, ".rs")
    assert result == [[17, 17, 11, 67]]
