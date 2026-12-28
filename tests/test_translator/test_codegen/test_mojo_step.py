"""``step`` and ``refract`` of vectors with scalars in Mojo output."""

import crosstl
from tools.coverage import validators

SOURCE = """shader m { compute { @numthreads(1, 1, 1) void main(RWStructuredBuffer<float> o @binding(0)) {
  vec2 a = vec2(o[0]); vec3 b = vec3(o[0]);
  a = step(0.5, a) + step(a, 0.5) + step(o[0], a) + refract(a, a, 0.5) + step(a, a);
  b = step(0.5, b) + refract(b, b, 0.5);
  o[1] = a.x + b.x + step(0.5, o[0]);
} } }"""


def test_a_constant_edge_names_its_type(tmp_path):
    path = tmp_path / "step.cgl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert "step(Float32(0.5), a)" in code and "step(a, Float32(0.5))" in code
    if not validators.missing("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log + code
