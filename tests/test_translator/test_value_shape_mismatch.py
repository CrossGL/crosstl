"""Values of the wrong shape and calls with the wrong number of arguments are refused before generation (#2272).

``float f = vec3(1.0);`` used to reach HLSL as it stands while the GLSL generator refused it, so the outcome depended
on the target and not on the program. ``crosstl.check`` raises the same diagnostics without generating code.
"""

import pytest

import crosstl
from crosstl.translator.semantics import (
    ArgumentCountError,
    InitializerShapeMismatchError,
    UndeclaredFunctionError,
    ValueShapeMismatchError,
)

PROGRAM = """
shader P {
    struct A { float x; };
    struct B { float x; };
    float add(float a, float b) { return a + b; }
    float scaled(float a, float by = 2.0) { return a * by; }
    vec2 pair(float a) { return vec2(a); }
    float over(float a) { return a; }
    float over(vec2 a, vec2 b) { return a.x + b.y; }
    float dot(float a, float b) { return a * b; }
    T same<T>(T a) { return a; }
    %s
    compute {
        buffer float data[];
        void main() {
            float x = data[1];
            vec2 v = vec2(x);
            %s
        }
    }
}
"""

REFUSED = [
    ("", "float f = vec3(1.0);", InitializerShapeMismatchError, "'float'", "'vec3'"),
    ("", "A a = 1.0;", InitializerShapeMismatchError, "'A'", "'float'"),
    ("", "A a; B b = a;", InitializerShapeMismatchError, "'B'", "'A'"),
    ("", "x = v;", ValueShapeMismatchError, "assignment to 'x'", "'vec2'"),
    ("", "data[0] = v;", ValueShapeMismatchError, "'data[...]'", "'vec2'"),
    ("", "v = vec3(x);", ValueShapeMismatchError, "'vec2'", "'vec3'"),
    ("", "A a; B b; b = a;", ValueShapeMismatchError, "'B'", "'A'"),
    ("", "x = pair(x);", ValueShapeMismatchError, "'float'", "'vec2'"),
    ("", "x = add(x, v);", ValueShapeMismatchError, "argument 2 of 'add'", "'vec2'"),
    ("", "x = add(x);", ArgumentCountError, "has 1 argument,", "takes 2"),
    ("", "x = add(x, x, x);", ArgumentCountError, "has 3 arguments,", "takes 2"),
    ("", "x = scaled();", ArgumentCountError, "has 0 arguments,", "takes 1 to 2"),
    ("", "x = over(x, x, x);", ArgumentCountError, "has 3", "takes 1 or 2"),
    (
        "float bad(vec2 a) { return a; }",
        "",
        ValueShapeMismatchError,
        "the result of 'bad' has type 'float'",
        "'vec2'",
    ),
    ("", "x = missing(x);", UndeclaredFunctionError, "'missing'", "not declared"),
]

ACCEPTED = [
    "x = v.x; v.xy = v.yx; v.x = x;",
    "vec2 w = v; w = v * x; w *= x; data[0] = w.y;",
    "x = scaled(x); x = scaled(x, x); x = add(x, 1);",
    "x = over(x) + over(v, v);",
    "x = same(x); v = same(v);",
    "x = dot(v, v) + dot(x, x);",
    "A a; A b = a; b = a; x = b.x;",
    "int i = x; uint u = i; x = u;",
]


def _translate(tmp_path, source, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(("declaration", "body", "error", "first", "second"), REFUSED)
def test_wrong_values_and_calls_are_refused(
    tmp_path, declaration, body, error, first, second
):
    source = PROGRAM % (declaration, body)
    for backend in ("metal", "directx", "opengl", "wgsl"):
        with pytest.raises(error) as raised:
            _translate(tmp_path, source, backend)
        assert first in str(raised.value) and second in str(raised.value)
    with pytest.raises(error) as raised:
        crosstl.check(source)
    assert first in str(raised.value) and second in str(raised.value)
    assert "target" not in str(raised.value)


@pytest.mark.parametrize("body", ACCEPTED)
def test_fitting_values_and_calls_are_accepted(tmp_path, body):
    source = PROGRAM % ("", body)
    assert crosstl.check(source) is None
    for backend in ("metal", "directx"):
        assert _translate(tmp_path, source, backend)


def test_an_imported_program_keeps_the_truncation_of_its_language(tmp_path):
    source = "#pragma cgl_rules(wrap)\n" + PROGRAM % (
        "float first(vec2 a) { return a; }",
        "x = first(vec3(x));",
    )
    assert crosstl.check(source) is None


def test_check_reports_syntax_errors_and_takes_text():
    with pytest.raises(SyntaxError):
        crosstl.check("shader P { compute { void main() { float x = ; } } }")
    with pytest.raises(TypeError):
        crosstl.check(b"shader P { }")
