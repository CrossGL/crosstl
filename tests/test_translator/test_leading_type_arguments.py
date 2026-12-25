"""Type arguments that lead a generic call, ``bump(vec2, w, w)``, are the same as ``bump<vec2>(w, w)`` (#3549, #4430)."""

import textwrap

import pytest

import crosstl

TARGETS = [
    "metal",
    "directx",
    "opengl",
    "wgsl",
    "vulkan",
    "slang",
    "cuda",
    "hip",
    "rust",
    "mojo",
]


def translate(tmp_path, body, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(textwrap.dedent("""
            shader P {
                struct Foo { float v; };
                T sel<T>(T a) { return a; }
                T sel<T>(T a, T b) { return b; }
                T first<T, U>(T a, U b) { return a; }
                void bump<T>(inout T value, T step) { value = value + step; }
                T nested<T>(T a) { return %s; }
                compute {
                    buffer float* outp;
                    void main() {
                        Foo f; f.v = outp[1]; vec2 w = vec2(outp[2]); vec2 s = w;
                        %s
                    }
                }
            }
            """) % body)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "leading, angled",
    [
        ("Foo g = sel(Foo, f); outp[0] = g.v;", "Foo g = sel<Foo>(f); outp[0] = g.v;"),
        ("outp[0] = sel(vec2, w, s).x;", "outp[0] = sel<vec2>(w, s).x;"),
        ("bump(vec2, w, s); outp[0] = w.x;", "bump<vec2>(w, s); outp[0] = w.x;"),
        (
            "outp[0] = first(float, int, 1.5, 2);",
            "outp[0] = first<float, int>(1.5, 2);",
        ),
    ],
)
def test_leading_types_are_type_arguments(tmp_path, backend, leading, angled):
    assert translate(tmp_path, ("a", leading), backend) == translate(
        tmp_path, ("a", angled), backend
    )


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "wgsl", "vulkan"])
def test_a_type_parameter_leads_a_call_in_a_generic_function(tmp_path, backend):
    body = "outp[0] = nested(1.5);"
    assert translate(tmp_path, ("sel(T, a)", body), backend) == translate(
        tmp_path, ("sel<T>(a)", body), backend
    )


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_a_value_in_scope_is_a_value(tmp_path, backend):
    """``Foo`` is a variable here, so the call has two values."""
    output = translate(
        tmp_path, ("a", "float Foo = 1.0; outp[0] = sel(Foo, 2.0);"), backend
    )
    assert "(Foo, 2.0)" in output
