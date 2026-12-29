"""Empty specializations still need a legal GLSL member and constructor."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.GLSL_codegen import OpenGLStructConstructionError


def translate(tmp_path, backend, fields, initializer, name="Tag"):
    path = tmp_path / "tag.cgl"
    path.write_text(
        f"""
        shader Probe {{
            struct {name}<T> {{ {fields} }}
            int read({name}<float> tag) {{ return 5; }}
            compute {{
                buffer int* result;
                int bump() {{ result[1] += 1; return result[1]; }}
                void main() {{
                    {name}<float> tag = {initializer};
                    result[0] = 7 + read(tag);
                }}
            }}
        }}
        """,
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


def compile_if_available(tmp_path, code):
    compiler = shutil.which("glslangValidator")
    if not compiler:
        return
    shader = tmp_path / "tag.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [compiler, "-S", "comp", str(shader)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["opengl", "opengles"])
@pytest.mark.parametrize("fields", ["", "static const int value = 3;"])
@pytest.mark.parametrize(
    "name,initializer,type_name",
    [
        ("Tag", "Tag<float>()", "Tag_float"),
        ("Tag", "{}", "Tag_float"),
        ("Tag", "{0}", "Tag_float"),
        ("gl_Tag", "{}", "crossgl_gl_Tag_float"),
    ],
)
def test_empty_specialization_and_constructor_agree(
    tmp_path, backend, fields, name, initializer, type_name
):
    code = translate(tmp_path, backend, fields, initializer, name)
    assert f"struct {type_name} {{\n    int _crossgl_empty;\n}};" in code
    assert f"{type_name} tag = {type_name}(0);" in code
    assert "7 + read(tag)" in code
    compile_if_available(tmp_path, code)


@pytest.mark.parametrize("backend", ["opengl", "opengles"])
def test_an_instance_field_keeps_its_type_and_value(tmp_path, backend):
    code = translate(
        tmp_path, backend, "static const int size = 1; T value;", "Tag<float>(5.0)"
    )
    assert "_crossgl_empty" not in code
    assert "float value;" in code
    assert "Tag_float tag = Tag_float(5.0);" in code
    compile_if_available(tmp_path, code)


@pytest.mark.parametrize("backend", ["opengl", "opengles"])
def test_do_not_discard_an_effectful_constructor_argument(tmp_path, backend):
    with pytest.raises(OpenGLStructConstructionError) as error:
        translate(tmp_path, backend, "static const int size = 1;", "Tag<float>(bump())")
    assert error.value.reason == "constructor-arguments-have-side-effects"
