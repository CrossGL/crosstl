"""Storage blocks and shared arrays that Rust and Mojo output refused or declared wrongly."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tools.coverage import validators

HEADER = """#version 450
layout(local_size_x = 4) in;
layout(binding = 0, std430) buffer B { float o[]; };
"""
# The block has no instance name, so CrossGL names its variable ``b``, as the function names its parameter.
REUSED_NAME = HEADER + """
float sum(float a, float b) { return a + b; }
void main() { float c = 2.0; o[0] = sum(o[1], c); }
"""
MIXED_BLOCK = HEADER + """
layout(binding = 1, std430) buffer C { vec4 v; mat4 m; int n; float t[]; } c;
void main() {
    c.v = vec4(1.0);
    c.n += 2;
    c.t[c.n] = c.m[1].x;
    o[0] = c.t[3] + float(c.t.length());
}
"""
SHARED_ARRAYS = HEADER + """
shared int values[8];
void fill(inout int a[8]) { a[1] = 3; }
void bump(inout int x) { x += 1; }
int third(int a[8]) { return a[2]; }
void main() {
    int copy[8] = values;
    copy[2] = 4;
    values = copy;
    fill(values);
    bump(values[2]);
    o[0] = float(third(values));
}
"""
ARRAY_SIZE = HEADER + """
layout(binding = 1) uniform sampler1DArray t;
void main() { o[0] = float(textureSize(t, 0).y); }
"""


def _translate(tmp_path, source, target="rust"):
    path = tmp_path / "kernel.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_block_keeps_its_buffer_when_a_function_uses_its_name(tmp_path):
    code = _translate(tmp_path, REUSED_NAME)
    name = re.search(r"binding = 0\)\] (\w+): &mut \[f32\]", code).group(1)
    assert name != "b"
    assert f"{name}[0] = sum({name}[1], c);" in code
    assert "UnsafePointer" in _translate(tmp_path, REUSED_NAME, "mojo")


def test_the_array_of_a_mixed_block_is_a_slice_at_the_same_binding(tmp_path):
    """The array starts at byte 84, after a vec4, a mat4 and an int: 21 floats into the block."""
    code = _translate(tmp_path, MIXED_BLOCK)
    assert re.search(r"binding = 1\)\] c: &mut \[C\]", code)
    assert re.search(r"binding = 1\)\] c_t: &mut \[f32\]", code)
    assert "c_t[(c[0].n + 21) as usize] = c[0].m.y_axis.x;" in code
    assert re.search(r"c_t\.len\(\) as u32\) as i32\) - 21\)", code)


@pytest.mark.parametrize(
    "members",
    # vec4 elements start at a multiple of 16, but not at whole elements of the array of structures.
    ["vec4 v; S t[];", "S t[]; "],
)
def test_an_array_that_starts_inside_an_element_is_not_moved(tmp_path, members):
    source = (
        HEADER
        + "struct S { vec4 a; vec4 b; };\n"
        + f"layout(binding = 1, std430) buffer C {{ {members} }} c;\n"
        + "void main() { o[0] = c.t[1].b.x; }\n"
    )
    if members.startswith("S"):
        assert "c[1].b.x" in _translate(tmp_path, source)
        return
    with pytest.raises(RustLoweringRefused):
        _translate(tmp_path, source)


@pytest.mark.parametrize(
    "source", [REUSED_NAME, MIXED_BLOCK, SHARED_ARRAYS, ARRAY_SIZE]
)
def test_rust_output_compiles(tmp_path, source):
    if not validators.available("rust"):
        pytest.skip("no Rust compiler for the generated program")
    verdict = validators.validate("rust", _translate(tmp_path, source), "compute")
    assert verdict.accepted, verdict.log


def test_a_runtime_array_behind_unused_members_is_the_buffer(tmp_path):
    source = """#version 450
layout(std430, binding = 0) buffer In { uint n; float v[]; } i;
layout(std430, binding = 1) buffer Out { float o[]; };
void main() { o[0] = i.v[2]; }
"""
    path = tmp_path / "tail.comp"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "= i_v[(2 + 1) as usize];" in code
