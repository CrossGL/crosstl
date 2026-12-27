"""Rust structures in buffers keep rust-gpu's byte offsets, whatever the target's own layout rules are."""

import struct

import pytest

from crosstl.translator.semantics.array_element_buffers import TARGETS as WRAPPED
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words

TARGETS = ["opengl", "directx", "vulkan", "metal", "cuda", "hip", "wgsl"]
PARAMS = """
use spirv_std::glam::*;
use spirv_std::spirv;
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Params { a: f32, b: Vec3, c: f32, d: f32, g: Vec2 }
"""


def kernel(parameters, body, items=PARAMS):
    return f"""{items}
#[spirv(compute(threads(1)))]
pub fn main(
    {parameters}
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32],
) {{
    {body}
}}
"""


SUM = "p.a + p.b.x * 2.0 + p.b.y * 4.0 + p.b.z * 8.0 + p.c * 16.0 - p.d + p.g.x * 0.5 + p.g.y * 0.25"


def buffer(kind, type_name):
    return f"#[spirv({kind}, descriptor_set = 0, binding = 0)] p: {type_name},"


def flat(source):
    return " ".join(parse_and_generate(source).split())


def total(values):
    weights = (1, 2, 4, 8, 16, -1, 0.5, 0.25)
    return sum(weight * value for weight, value in zip(weights, values))


def test_array_elements_are_read_at_their_offsets(tmp_path):
    source = kernel(
        buffer("storage_buffer", "&[Params]"),
        "for i in 0..2 { let q = p[i]; o[i] = " + SUM.replace("p.", "q.") + "; }",
    )
    inputs = [float(value) for value in range(1, 17)]
    words = computed_words(tmp_path, source, inputs, 2)
    assert struct.unpack("<2f", struct.pack("<2I", *words)) == (
        total(inputs[:8]),
        total(inputs[8:]),
    )


def test_a_buffer_of_one_structure_is_read_at_its_offsets(tmp_path):
    source = kernel(buffer("storage_buffer", "&Params"), f"o[0] = {SUM};")
    inputs = [float(value) for value in range(3, 11)]
    words = computed_words(tmp_path, source, inputs, 1)
    assert struct.unpack("<f", struct.pack("<I", *words)) == (total(inputs),)


def test_rows_of_vectors_have_the_stride_of_rust(tmp_path):
    source = kernel(
        buffer("storage_buffer", "&[[Vec3; 2]]"),
        "o[0] = p[1][1].z; o[1] = p[0][1].x;",
        "use spirv_std::glam::*;\nuse spirv_std::spirv;",
    )
    words = computed_words(tmp_path, source, [float(i) for i in range(12)], 2)
    assert struct.unpack("<2f", struct.pack("<2I", *words)) == (11.0, 3.0)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("kind", ["storage_buffer", "uniform"])
def test_structures_translate(target, kind):
    assert translate(kernel(buffer(kind, "&Params"), f"o[0] = {SUM};"), target)


@pytest.mark.parametrize("target", TARGETS)
def test_rows_translate(target):
    source = kernel(
        buffer("storage_buffer", "&[[Vec2; 2]]"),
        "o[0] = p[1][1].y;",
        "use spirv_std::glam::*;\nuse spirv_std::spirv;",
    )
    text = translate(source, target)
    assert ("cgl_elements" in text) == (target in WRAPPED)


def test_only_layouts_that_differ_are_marked():
    marked = flat(kernel(buffer("uniform", "&Params"), f"o[0] = {SUM};"))
    assert "@buffer_layout(metal)" in marked
    items = PARAMS.replace("b: Vec3, c: f32, d: f32, g: Vec2", "b: f32")
    plain = flat(kernel(buffer("uniform", "&Params"), "o[0] = p.a + p.b;", items))
    assert "buffer_layout" not in plain


def test_push_constants_keep_their_offsets():
    source = kernel("#[spirv(push_constant)] p: &Params,", f"o[0] = {SUM};")
    assert "@buffer_layout(scalar)" in flat(source)
    assert "scalar" in translate(source, "opengl")
