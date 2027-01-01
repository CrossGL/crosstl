"""Resolve CrossGL user and math library functions with distinct argument counts."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "helper, expression, accepted",
    [
        ("float saturate(float x, float y) { return x+y; }", "saturate()", (1, 2)),
        ("float roundEven() { return 1.0; }", "roundEven(1.0, 2.0)", (0, 1)),
        ("float clamp(float x) { return x; }", "clamp(fin[i], 1.0)", (1, 3)),
        ("float mix() { return 0.0; }", "mix(1.0, 2.0)", (0, 3)),
        (
            "float sqrt(float a, float b, float c=1.0) { return a+b+c; }",
            "sqrt()",
            (1, 2, 3),
        ),
        (
            "float atan(float a, float b, float c, float d) { return c; }",
            "atan(1.0, 2.0, 3.0)",
            (1, 2, 4),
        ),
    ],
)
def test_both_sets_of_signatures_in_the_diagnostic(
    tmp_path, monkeypatch, helper, expression, accepted
):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("invalid call reached a shader generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    source = program(f"fin[i] = {expression};", helper)
    path = tmp_path / "math.cgl"
    path.write_text(source)
    for action in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(path, "vulkan"),
        lambda: crosstl.translate(path, "directx"),
    ):
        with pytest.raises(TranslationDiagnostic) as error:
            action()
        diagnostic = error.value
        assert (
            diagnostic.project_diagnostic_code
            == "project.translate.crossgl-argument-count"
        )
        assert diagnostic.function_name == expression.partition("(")[0]
        assert diagnostic.accepted_counts == accepted


def test_unary_dot_does_not_disable_checks_on_the_binary_builtin():
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(
            program(
                "fin[i] = dot(outp[i], outp[i].xy);",
                "float dot(float x) { return x; }",
            )
        )
    assert error.value.argument_position == 2
    assert error.value.function_name == "dot"


MIXED = """
shader Both {
    float mix(float x, float add = 7.0) { return x + add; }
    float clamp(float x) { return 2.0 * x; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = data[i];
            float mix_fn = 3.0;
            data[i] = mix(x) + mix(x, 1.0, 0.5) + clamp(x) + clamp(x, 0.0, 1.0) + mix_fn;
        }
    }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_user_default_and_library_calls_use_distinct_functions(tmp_path, target):
    values = [-2.0, -1.0, 0.0, 0.5, 1.0, 3.0]
    crosstl.check(MIXED)
    (out,) = kernel_values(
        tmp_path, MIXED, target, [("f", values)], len(values), suffix=".cgl"
    )
    assert out == [
        x + 7 + (x + 1) * 0.5 + 2 * x + min(max(x, 0), 1) + 3 for x in values
    ]


@pytest.mark.parametrize(
    "name",
    (
        "acosh asinh atanh cosh degrees exp10 expm1 fabs frac isfinite isinf isnan "
        "log10 log1p radians rcp rint roundEven saturate sinh tanh"
    ).split(),
)
def test_unary_builtins_check_argument_counts(name):
    crosstl.check(program(f"let value = {name}(fin[i]);"))
    for count, arguments in [(0, ""), (2, "fin[i], 1.0")]:
        with pytest.raises(TranslationDiagnostic) as error:
            crosstl.check(program(f"let value = {name}({arguments});"))
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-argument-count"
        )
        assert error.value.function_name == name
        assert error.value.accepted_counts == (1,)
        assert error.value.argument_count == count


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_unary_calls_and_user_overloads_reach_different_functions(tmp_path, target):
    source = """shader Unary {
        float saturate(float x, float add) { return x + add; }
        float roundEven(float x, float scale) { return x * scale; }
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* data;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = data[i];
                data[i] = saturate(x, 3.0) + saturate(x)
                        + roundEven(x, 2.0) + roundEven(x);
            }
        }
    }"""
    crosstl.check(source)
    values = [-2.5, -1.5, -1.0, 0.0, 0.5, 1.0, 1.5, 2.5]
    (out,) = kernel_values(
        tmp_path, source, target, [("f", values)], len(values), suffix=".cgl"
    )
    assert out == [x + 3 + min(max(x, 0), 1) + x * 2 + round(x) for x in values]
