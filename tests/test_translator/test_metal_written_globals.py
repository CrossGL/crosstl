"""Module-scope variables the program writes, and threadgroup variables no function names, in Metal output.

Metal program-scope variables live in the ``constant`` address space (Metal Shading Language Specification 4.2), so a
variable that a function writes becomes a local of each entry, passed by ``thread`` reference to the functions that
reach it. Threadgroup storage that nothing uses has no observable effect and is left out.
"""

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

WGSL = """
var<private> seed: u32;
var<workgroup> spare: array<f32, 4>;
@group(0) @binding(0) var<storage, read_write> o: array<u32>;
fn next() { seed = seed * 7u + 1u; }
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { seed = id.x; next(); o[id.x] = seed; }
"""
GLSL = """#version 450
layout(local_size_x = 4) in;
uint seed;
shared float spare[4];
layout(std430, binding = 0) buffer B { uint o[]; };
void next() { seed = seed * 7u + 1u; }
void main() { seed = gl_GlobalInvocationID.x; next(); o[gl_GlobalInvocationID.x] = seed; }
"""
CROSSGL = """shader main {
  struct State { float a; vec2 b; };
  float total = 2.0;
  float scale = 3.0;
  State state;
  float parts[3];
  void put(out float v) { v = 4.0; }
  void bump(float v) { total += v; state.b.x = v; put(parts[2]); }
  %s
}"""
STAGES = """
  vertex { vec4 main() @ gl_Position { bump(scale); return vec4(total, state.b.x, parts[2], 1.0); } }
  fragment { vec4 main() @ gl_FragColor { bump(scale); return vec4(total); } }
"""


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"globals{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("source, suffix", ((WGSL, ".wgsl"), (GLSL, ".comp")))
def test_written_variable_is_a_local_of_the_entry(tmp_path, source, suffix):
    output = _translate(tmp_path, source, suffix)
    assert "void next(thread uint& seed)" in output
    entry = output[output.index("kernel void") :]
    assert "uint seed = " in entry
    assert "next(seed);" in entry
    assert "constant uint seed" not in output
    assert "spare" not in output


def test_every_entry_has_its_own_copy_of_each_written_variable(tmp_path):
    output = _translate(tmp_path, CROSSGL % STAGES, ".cgl")
    assert (
        "void bump(float v, thread float& total, thread State& state, thread float (&parts)[3])"
        in output
    )
    for stage in ("vertex float4", "fragment float4"):
        entry = output[output.index(stage) :]
        entry = entry[: entry.index("\n}")]
        assert "float total = 2.0;" in entry
        assert "State state = {};" in entry
        assert "bump(scale, total, state, parts);" in entry
    # A variable that is only read stays a program-scope constant.
    assert "constant float scale = 3.0;" in output


def test_parameter_named_like_the_written_variable_keeps_its_own_value(tmp_path):
    source = """shader main {
      float total = 2.0;
      void bump() { total += 1.0; }
      float outer(float total) { bump(); return total; }
      fragment { vec4 main() @ gl_FragColor { return vec4(outer(1.0)); } }
    }"""
    output = _translate(tmp_path, source, ".cgl")
    assert "float outer(float total_, thread float& total)" in output
    assert "bump(total);\n    return total_;" in output


def test_threadgroup_variable_of_a_file_without_an_entry_point_is_still_refused(
    tmp_path,
):
    source = "groupshared float spare[4];\nfloat twice(float v) { return v * 2.0; }\n"
    with pytest.raises(MetalLoweringRefused, match="groupshared global: 'spare'"):
        _translate(tmp_path, source, ".hlsl")
