"""The element type of a vector in casts, constructors and type arguments (#3749, #3750, #3815, #3816)."""

import textwrap

import pytest

import crosstl
from crosstl.translator.semantics import UndeclaredTypeError, VectorElementTypeError
from crosstl.translator.semantics.builtin_type_names import vector_type_name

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


def translate(tmp_path, body, backend, declarations=""):
    path = tmp_path / "shader.cgl"
    path.write_text(textwrap.dedent("""
            shader P {
                typedef float real;
                typedef real scalar;
                struct S { float a; };
                enum Kind { A, B }
                T pick<T>(T x) { return x; }
                %s
                compute {
                    buffer float* outp;
                    void main() {
                        %s
                    }
                }
            }
            """) % (declarations, body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_vector_type_names():
    assert vector_type_name("float", 2) == "vec2"
    assert vector_type_name("bool", 4) == "bvec4"
    assert vector_type_name("half", 3) == "half3"
    assert vector_type_name("f16", 2) == "vec2<f16>"
    assert vector_type_name("real", 2) == "vec2<real>"


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("alias", ["real", "scalar"])
def test_alias_in_a_cast_and_in_type_arguments_is_the_aliased_type(
    tmp_path, backend, alias
):
    """The program reads the same as one that names ``float``."""
    template = (
        "vec2 d = (vec2<{0}>)vec2(outp[1]); outp[0] = d.x; outp[2] = pick<vec2<{0}>>(d).y; "
        "outp[3] = pick<{0}>(outp[1]); {0} a[2] = {{1.0, 2.0}}; outp[4] = pick<{0}[2]>(a)[1];"
    )
    output = translate(tmp_path, template.format(alias), backend)
    expected = translate(tmp_path, template.format("float"), backend)
    if backend in {"metal", "directx", "opengl"}:
        # These generators declare the program's aliases and may use one as a declaration's type.
        output = output.replace(f"    {alias} a[2]", "    float a[2]")
    assert output == expected


def test_block_alias_shadows_a_program_alias_in_type_arguments(tmp_path):
    output = translate(
        tmp_path,
        "typedef int real; outp[0] = float(pick<vec2<real>>(ivec2(1)).x + pick<real>(2));",
        "wgsl",
    )
    assert "pick_vec2_i32(" in output
    assert "pick_i32(" in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "wgsl", "vulkan"])
def test_vector_cast_in_a_generic_function(tmp_path, backend):
    output = translate(
        tmp_path,
        "outp[0] = twice<float>(outp[1]);",
        backend,
        "T twice<T>(T x) { vec2<T> v = (vec2<T>)vec2<T>(x, x); return v.x + pick<vec2<T>>(v).y; }",
    )
    assert "T2" not in output


@pytest.mark.parametrize(
    "body",
    [
        "vec2<f16> d = (vec2<f16>)vec2(outp[1]); outp[0] = float(d.x);",
        "outp[0] = float(pick<vec2<f16>>(vec2<f16>(outp[1])).x);",
        "outp[0] = float(((vec2<i16>)vec2(outp[1])).x);",
    ],
)
@pytest.mark.parametrize("backend", ["metal", "directx", "slang", "cuda", "hip"])
def test_sized_element_types_in_casts_and_type_arguments(tmp_path, backend, body):
    output = translate(tmp_path, body, backend)
    assert "f162" not in output and "i162" not in output


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("slang", "int3 v = int3(1, 2, 3);"),
        ("cuda", "int3 v = make_int3(1, 2, 3);"),
        ("hip", "int3 v = make_int3(1, 2, 3);"),
    ],
)
def test_constructor_with_an_element_type_is_the_vector_types(
    tmp_path, backend, expected
):
    output = translate(
        tmp_path, "ivec3 v = vec3<int>(1, 2, 3); outp[0] = float(v.x);", backend
    )
    assert expected in output


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "body, name",
    [
        ("vec2<vec2<float>> d;", "vec2"),
        ("vec2<S> d;", "S"),
        ("vec3<Kind> d;", "Kind"),
        ("vec2<S>(outp[1]);", "S"),
    ],
)
def test_element_type_that_is_no_scalar_is_refused(tmp_path, backend, body, name):
    with pytest.raises(VectorElementTypeError) as error:
        translate(tmp_path, body + " outp[0] = outp[1];", backend)
    assert error.value.type_name == name
    assert (
        error.value.project_diagnostic_code == "project.translate.vector-element-type"
    )


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "value",
    [
        "vec2<foo>(outp[1])",
        "(vec2<foo>)vec2(outp[1])",
        "pick<vec2<foo>>(vec2(outp[1]))",
    ],
)
def test_undeclared_element_type_is_refused(tmp_path, backend, value):
    with pytest.raises(UndeclaredTypeError, match="type 'foo' is not declared"):
        translate(tmp_path, f"vec2 d = {value}; outp[0] = d.x;", backend)
