"""An unsuffixed CrossGL floating literal is the ``double`` nearest its decimal value where a ``double`` is required.

CUDA, HIP and OpenCL C output wrote ``0.1f`` there, which is 0.100000001490116.
"""

from __future__ import annotations

import pytest

import crosstl

C_FAMILY = ("cuda", "hip", "opencl")


def _translate(tmp_path, body, target, declarations=""):
    path = tmp_path / "doubles.cgl"
    path.write_text(f"""shader Doubles {{
  {declarations}
  compute {{
    RWStructuredBuffer<double> wide @register(u0);
    RWStructuredBuffer<float> narrow @register(u1);
    layout(local_size_x = 1) in;
    void main() {{
      double d = wide[0];
      double e = wide[1];
      {body}
    }}
  }}
}}
""")
    text = crosstl.translate(str(path), backend=target, format_output=False)
    return "".join(text.split())


@pytest.mark.parametrize("target", C_FAMILY)
@pytest.mark.parametrize(
    "body",
    [
        "double x = 0.3; wide[2] = x;",
        "wide[2] = 0.3;",
        "wide[2] = -0.3;",
        "wide[2] += 0.3;",
        "wide[2] = d * 0.3;",
        "wide[2] = 0.3 - d;",
        "wide[2] = d > 0.3 ? d : e;",
        "wide[2] = d > e ? 0.3 : d;",
        "wide[2] = double(0.3);",
        "wide[2] = max(d, 0.3);",
        "wide[2] = mix(d, e, 0.3);",
        "dvec2 v = dvec2(0.3, d); wide[2] = v.x;",
        "double t[2] = {0.3, d}; wide[2] = t[0];",
        "wide[2] = scaled(0.3);",
        "wide[2] = constant();",
        "wide[2] = K;",
    ],
)
def test_a_literal_in_a_double_context_is_a_double(tmp_path, body, target):
    declarations = """static const double K = 0.3;
  double scaled(double x) { return x; }
  double constant() { return 0.3; }"""
    if target == "opencl" and "{0.3" not in body:
        declarations = declarations.replace("static ", "")
    text = _translate(tmp_path, body, target, declarations)
    assert "0.3" in text
    assert "0.3f" not in text


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_each_member_of_a_structure_takes_its_own_type(tmp_path, target):
    text = _translate(
        tmp_path,
        "Pair p = Pair{a: 0.3, b: 0.7}; Pair q = {0.3, 0.7}; wide[2] = p.a + q.a; narrow[0] = p.b + q.b;",
        target,
        "struct Pair { double a; float b; };",
    )
    assert text.count("0.3,0.7f") == 2


@pytest.mark.parametrize("target", C_FAMILY)
def test_other_literals_keep_the_binary32_value(tmp_path, target):
    text = _translate(
        tmp_path,
        "narrow[0] = 0.3; narrow[1] = narrow[0] * 0.3; narrow[2] = float(d) + 0.3; wide[2] = 0.7f; "
        "wide[3] = d * 0.7f; wide[4] = both(d, 0.3);",
        target,
        "double both(double x, float y) { return x + y; }",
    )
    assert text.count("0.3f") == text.count("0.3") == 4
    assert text.count("0.7f") == text.count("0.7") == 2


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_the_empty_initializer_of_an_enum_has_no_members_to_type(tmp_path, target):
    text = _translate(
        tmp_path,
        "Mode mode = {}; wide[2] = 0.3;",
        target,
        "enum Mode { First, Second };",
    )
    assert "mode=" in text
    assert "wide[2]=0.3;" in text
