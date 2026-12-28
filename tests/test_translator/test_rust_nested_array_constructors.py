"""``float[2][3](float[3](...), float[3](...))`` in Rust output, which WGSL's nested arrays are read into."""

import crosstl
from tools.coverage import validators

PROGRAM = """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var a: array<array<f32, 3>, 2>;
    var b = array<array<i32, 2>, 2>(array<i32, 2>(1, 2), array<i32, 2>(3, 4));
    a[id.x & 1][2] = f32(b[1][id.x & 1]);
    o[id.x] = a[0][2] + a[1][2];
}
"""


def test_nested_constructors_are_nested_arrays(tmp_path):
    path = tmp_path / "kernel.wgsl"
    path.write_text(PROGRAM, encoding="utf-8")
    code = crosstl.translate(str(path), "rust", format_output=False)
    assert "[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]" in code
    assert "[[1, 2], [3, 4]]" in code
    if not validators.missing("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log + code
