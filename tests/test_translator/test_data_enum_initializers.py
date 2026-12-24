"""``{}`` has no value for an enumeration whose variants carry data (#3819)."""

import textwrap

import pytest

import crosstl
from crosstl.translator.semantics import EnumInitializerError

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
                enum Shape { Circle(float), Square }
                enum Mode { A, B }
                typedef Shape Form;
                struct Holder { Shape shape; float weight; };
                Shape make() { return %s; }
                compute {
                    buffer float* outp;
                    void main() { %s outp[0] = 1.0; }
                }
            }
            """) % body)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "result, body",
    [
        ("Shape::Square", "Shape s = {};"),
        ("Shape::Square", "Form s = {};"),
        ("Shape::Square", "Shape s = Shape::Square; s = {};"),
        ("Shape::Square", "Holder h = {{}, 1.0};"),
        ("Shape::Square", "Shape s[2] = {};"),
        ("{}", ""),
    ],
)
def test_an_empty_list_is_refused(tmp_path, backend, result, body):
    with pytest.raises(EnumInitializerError, match="'Shape'") as error:
        translate(tmp_path, (result, body), backend)
    assert error.value.project_diagnostic_code == (
        "project.translate.enum-initializer-invalid"
    )
    assert "Shape::Circle" in str(error.value)


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "hip"])
def test_a_plain_enumeration_is_zero(tmp_path, backend):
    output = translate(tmp_path, ("Shape::Square", "Mode m = {};"), backend)
    assert "int m = 0;" in output
