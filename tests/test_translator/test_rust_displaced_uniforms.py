"""A ``uniform`` structure whose Rust layout differs from std140 is held with padding, and read member by member."""

import crosstl
from tools.coverage import validators

PROGRAM = """
struct Light { on: u32, color: vec3<f32> }
struct Params { a: f32, b: vec3<f32>, m: mat3x3<f32>, lights: array<Light, 2>, g: vec2<f32> }
struct Plain { a: f32, b: f32 }
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<uniform> plain: Plain;
fn tint(light: Light) -> f32 { return light.color.y; }
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let whole = params;
    o[id.x] = params.b.y + params.m[1].x + tint(params.lights[id.x & 1]) + whole.g.y + plain.b;
}
"""


def test_offsets_of_the_held_structure_are_std140(tmp_path):
    path = tmp_path / "kernel.wgsl"
    path.write_text(PROGRAM, encoding="utf-8")
    code = crosstl.translate(str(path), "rust", format_output=False)
    held = code[code.index("struct Params_std140 {") :]
    held = held[: held.index("}")]
    fields = [
        line.split("pub ")[1].strip(" ,") for line in held.splitlines()[1:] if line
    ]
    assert fields[:5] == ["a: f32", "_pad0: u32", "_pad1: u32", "_pad2: u32", "b: Vec3"]
    assert "m: [Vec4; 3]" in fields
    # Rust and std140 agree on this one, which stays as it was written.
    assert "plain: &Plain" in code
    if not validators.missing("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log + code
