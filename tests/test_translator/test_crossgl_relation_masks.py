"""Each lane of a CrossGL relational built-in contributes to its mask."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import kernel_values

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "name",
    [
        "lessThan",
        "lessThanEqual",
        "greaterThan",
        "greaterThanEqual",
        "equal",
        "notEqual",
    ],
)
def test_relations_need_compatible_vector_widths(tmp_path, name):
    text = program(f"bool v = any({name}(outp[i].xy, outp[i]));")
    path = tmp_path / "width.cgl"
    path.write_text(text)
    for target in [None, *crosstl.supported_backends()]:
        with pytest.raises(TranslationDiagnostic) as error:
            if target is None:
                crosstl.check(text)
            else:
                crosstl.translate(path, target)
        diagnostic = error.value
        assert (
            diagnostic.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert diagnostic.function_name == name
        assert diagnostic.argument_position == 2
        assert diagnostic.source_type == "vec3"
        assert "expected 2 components" in str(diagnostic)
        assert diagnostic.target == (target or "cgl")


def test_relation_overload_accepts_different_vector_widths():
    crosstl.check(
        program(
            "bool match = equal(outp[i], outp[i].xy);",
            "bool equal(vec3 v, vec2 u) { return v.x == u.y; }",
        )
    )


@pytest.mark.parametrize("target", ["metal", "wgsl", "opengl"])
def test_scalar_first_keeps_the_reduction(tmp_path, target):
    path = tmp_path / "once.cgl"
    path.write_text(
        program(
            "bool v = any(lessThan(probe(fin[i]), outp[i])); fin[i] = v ? 1.0 : 0.0;",
            "float probe(float x) { return x + 1.0; }",
        )
    )
    code = crosstl.translate(path, target, format_output=False)
    assert "any(" in code
    # Count calls on the input buffer, excluding the GLSL prototype.
    assert code.count("probe(fin[") == 1


@pytest.mark.parametrize(
    "target", ["vulkan", "opengl", "directx", "wgsl", "slang", "rust"]
)
def test_all_lanes_of_a_scalar_vector_relation(tmp_path, target):
    source = program("""
        float x = fin[i];
        vec3 v = vec3(x - 1.0, x, x + 1.0);
        float a = any(lessThan(x, v)) ? 1.0 : 0.0;
        float b = all(notEqual(x, v)) ? 1.0 : 0.0;
        float c = any(greaterThan(v, x)) ? 1.0 : 0.0;
        outp[i] = vec3(a, b, c);
    """)
    values = [-5.0, 0.0, 1.0, 3.0]
    output = [77.0] * (4 * (len(values) + 1))
    buffers = kernel_values(
        tmp_path,
        source,
        target,
        [("f", values), ("f", output)],
        len(values),
        suffix=".cgl",
    )
    assert buffers[0] == values
    for i in range(len(values)):
        assert buffers[1][4 * i : 4 * i + 3] == [1.0, 0.0, 1.0]
    assert buffers[1][-4:] == [77.0] * 4


@pytest.mark.parametrize(
    "target", ["opengl", "vulkan", "directx", "wgsl", "slang", "rust"]
)
def test_scalar_and_mixed_relation_operands(tmp_path, target):
    source = program("""
        float x = fin[i];
        ivec3 v = ivec3(-1, 0, 1);
        float a = any(lessThan(x, 0.0)) ? 1.0 : 0.0;
        float b = all(lessThan(v, x)) ? 1.0 : 0.0;
        float c = any(equal(x, v)) ? 1.0 : 0.0;
        outp[i] = vec3(a, b, c);
    """)
    values = [-2.0, -0.5, 0.0, 1.0, 1.5]
    output = [77.0] * (4 * (len(values) + 1))
    buffers = kernel_values(
        tmp_path,
        source,
        target,
        [("f", values), ("f", output)],
        len(values),
        suffix=".cgl",
    )
    assert buffers[0] == values
    for i, x in enumerate(values):
        assert buffers[1][4 * i : 4 * i + 3] == [
            float(x < 0),
            float(x > 1),
            float(x in (-1, 0, 1)),
        ]
    assert buffers[1][-4:] == [77.0] * 4
