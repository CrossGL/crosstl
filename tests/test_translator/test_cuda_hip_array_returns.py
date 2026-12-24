"""CUDA and HIP functions that return arrays, and compound products with a matrix."""

import pytest

import crosstl
from crosstl.translator.codegen.cuda_refusals import CudaLoweringRefused
from tools.coverage import validators

SOURCE = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float given[]; };
layout(std430, binding = 1) buffer B { float o[]; };
struct S { float a[2]; int k; };
float[3] spread(float x) { return float[3](x, x * 2.0, x + 1.0); }
float[2][3] grid(float x) { float[2][3] g; g[0] = spread(x); g[1] = spread(x + 1.0); return g; }
vec2[2] pair(vec2 v) { vec2 r[2] = vec2[2](v, v.yx); return r; }
float[3] pass(float x) { return spread(x * 3.0); }
float sum(float v[3]) { v[0] += 1.0; return v[0] + v[1] + v[2]; }
S make(float x) { S s; s.a = float[2](x, x); s.k = 1; return s; }
float[2] member(S s) { return s.a; }
void main() {
  float a[3] = spread(given[0]);
  a = pass(a[1]);
  const float[3] c = spread(2.0);
  float g[2][3] = grid(given[1]);
  int k = int(given[2]);
  S s = make(given[1]);
  s.a = member(s);
  o[0] = a[0]; o[1] = a[2]; o[2] = g[1][2]; o[3] = pair(vec2(given[0], given[1]))[1].x;
  o[4] = spread(given[3])[k]; o[5] = sum(spread(1.0)); o[6] = grid(4.0)[1][0] + c[1]; o[7] = s.a[1];
  mat2 m = mat2(given[0], given[1], given[2], given[3]); mat2 n = mat2(1.0, 2.0, 3.0, 4.0);
  m *= n; vec2 v = vec2(1.0, 2.0); v *= m; m[0] *= 2.0;
  o[8] = m[0].x; o[9] = m[1].y; o[10] = v.x; o[11] = v.y;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "probe.comp"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code
    return code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_an_array_is_returned_in_a_structure(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    assert "__device__ cgl_array<float, 3> spread(float x)" in code
    assert "return {{x, (x * 2.0f), (x + 1.0f)}};" in code
    assert "__device__ cgl_array<float[3], 2> grid(float x)" in code
    assert "return spread((x * 3.0f));" in code
    assert "return {{s.a[0], s.a[1]}};" in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_call_is_copied_into_the_array_it_initializes(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    assert "float a[3]; cgl_array_store(a, spread(" in code
    assert "cgl_array_store(a, pass(a[1]));" in code
    # The copy writes the array after its declaration, so it cannot be const.
    assert "const float c[3]" not in code
    assert "cgl_array_store(s.a, member(s));" in code
    assert "sum(spread(1.0f))" in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_compound_product_with_a_matrix_is_written_out(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    assert "m = (m * n);" in code
    assert "v = (v * m);" in code


def test_a_member_initialized_from_a_call_is_refused(tmp_path):
    source = SOURCE.replace("S s = make(given[1]);", "S s = S(member(make(1.0)), 2);")
    with pytest.raises(CudaLoweringRefused, match="initialized from a call"):
        _translate(tmp_path, source, "cuda")


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_member_initialized_from_an_array_lists_its_elements(tmp_path, target):
    source = SOURCE.replace(
        "S s = make(given[1]);", "float q[2]; q[0] = q[1] = given[1]; S s = S(q, 2);"
    )
    assert "{{q[0], q[1]}, 2}" in _translate(tmp_path, source, target)
