"""Keep implicit scalar broadcasts, but reject lossy vector matches before lowering."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def program(expression, helpers=""):
    return f"""shader Components {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer vec3* values;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                vec3 v = values[i];
                vec2 u = v.xy;
                let r = {expression};
            }}
        }}
    }}"""


@pytest.mark.parametrize(
    "expression,position,lanes",
    [
        ("min(u,v)", 2, 2),
        ("max(v,u)", 2, 3),
        ("clamp(u, 0.0, v)", 3, 2),
        ("mix(v,v,u)", 3, 3),
        ("lerp(u,v,0.5)", 2, 2),
        ("smoothstep(0.1,u,v)", 3, 2),
        ("step(v,u)", 2, 3),
        ("pow(v,u)", 2, 3),
        ("atan(u,v)", 2, 2),
        ("atan2(v,u)", 2, 3),
        ("mod(u,v)", 2, 2),
        ("fmod(v,u)", 2, 3),
        ("ldexp(u,ivec3(1))", 2, 2),
        ("copysign(v,u)", 2, 3),
        ("nextafter(u,v)", 2, 2),
        ("fma(v,v,u)", 3, 3),
        ("mad(u,v,u)", 2, 2),
        ("min(v.xy, vec4(v,1.0))", 2, 2),
        ("mix(v,v,bvec2(true))", 3, 3),
    ],
)
def test_mismatched_builtin_widths(expression, position, lanes):
    with pytest.raises(
        TranslationDiagnostic, match=f"expected {lanes} components"
    ) as error:
        crosstl.check(program(expression))
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-argument"
    )
    assert error.value.function_name == expression.split("(")[0]
    assert error.value.argument_position == position


def test_never_emit_a_truncated_exponent(tmp_path, monkeypatch):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail(
            "ldexp with different mantissa and exponent widths reached code generation"
        )

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    path = tmp_path / "scale.cgl"
    path.write_text(program("ldexp(u,ivec3(1))"))
    for backend in ("directx", "opengl", "metal", "vulkan", "wgsl", "opencl"):
        with pytest.raises(TranslationDiagnostic) as error:
            crosstl.translate(path, backend=backend, format_output=False)
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert error.value.argument_position == 2


@pytest.mark.parametrize(
    "expression",
    [
        "min(v, 1.0)",
        "clamp(v, 0.0, 1.0)",
        "smoothstep(0.0, 1.0, v)",
        "atan(v)",
        "mix(u, v.xy, 0.5)",
        "mix(v,v,bvec3(true))",
        "ldexp(v,ivec3(1))",
        "fma(u, v.xy, u)",
    ],
)
def test_allow_matching_vectors_and_scalar_arguments(expression):
    crosstl.check(program(expression))


def test_user_overload_can_combine_widths():
    crosstl.check(
        program("min(u,v)", "float min(vec2 a, vec3 b) { return a.x + b.z; }")
    )
