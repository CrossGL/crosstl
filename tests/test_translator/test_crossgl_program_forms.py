"""CrossGL programs that WGSL and Slang output refused or wrote as invalid code."""

import re

import pytest

import crosstl
from tools.coverage import validators

COMPUTE = "compute { layout(local_size_x = 8) in; %s void main() { %s } }"

POINTERS = (
    """shader main {
  float get(readonly buffer float* m, int i) { return m[i]; }
  void put(buffer float* m, int i, float v) { m[i] = v; }
  void both(buffer float* m, readonly buffer float* n) { put(m, 1, get(n, 1)); }
  %s }"""
    % COMPUTE
    % (
        "readonly buffer float* a; buffer float* o;",
        "both(o, a); put(o, 3, get(a, 0));",
    )
)

FLAGS = (
    """shader main {
  struct Item { vec3 a; bool on; bvec2 both; bool each[2]; };
  struct Scene { Item items[4]; float time; };
  uniform Scene scene; uniform Item one; uniform bool loose; uniform bvec3 three;
  float pick(Item m) { return m.on && m.each[1] ? 1.0 : 2.0; }
  %s }"""
    % COMPUTE
    % (
        "buffer float* o;",
        "Item m = one; m.on = !m.on; if (loose && three.y) o[0] = pick(m) + pick(scene.items[1]) + float(one.both.x);",
    )
)


def _translate(tmp_path, source, target, name="in.cgl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if validators.command({"wgsl": "naga", "slang": "slangc"}[target]):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log + code
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("target", ["slang", "wgsl"])
@pytest.mark.parametrize("source", [POINTERS, FLAGS])
def test_the_output_is_valid(tmp_path, source, target):
    _translate(tmp_path, source, target)


def test_slang_helpers_take_the_buffers_themselves(tmp_path):
    code = _translate(tmp_path, POINTERS, "slang")
    assert "float get(StructuredBuffer<float> m, int i)" in code
    assert "void put(RWStructuredBuffer<float> m, int i, float v)" in code


def test_wgsl_uniforms_hold_flags_as_words(tmp_path):
    code = _translate(tmp_path, FLAGS, "wgsl")
    assert "var<uniform> loose: u32;" in code
    assert "var<uniform> three: vec3<u32>;" in code
    assert "m.on = u32(!(m.on != 0u));" in code


def test_slang_entry_points_beside_core_functions(tmp_path):
    source = """extern "C" __global__ void step(float *o) { o[0] = 1; }
extern "C" __global__ void sort(float *o) { o[0] = 2; }"""
    code = _translate(tmp_path, source, "slang", "in.cu")
    assert "void step_entry()" in code
    assert "void sort()" in code


def test_slang_keywords_as_names(tmp_path):
    source = (
        """shader main {
  struct Item { float new; int b; };
  float defer(float let) { return let + 1.0; }
  %s }"""
        % COMPUTE
        % (
            "buffer float* o;",
            "float new = 1.0; Item s; s.new = 3.0; o[0] = new + s.new + defer(new);",
        )
    )
    code = _translate(tmp_path, source, "slang")
    assert "o[0] = new_ + s.new_ + defer_(new_);" in code
