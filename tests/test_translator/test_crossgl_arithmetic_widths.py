"""CrossGL arithmetic must not silently discard components during lowering."""

from pathlib import Path

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def program(body, helpers=""):
    return f"""shader Arithmetic {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer vec3* values;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                vec3 v = values[i];
                vec2 u = v.xy;
                float f = v.z;
                {body}
            }}
        }}
    }}"""


@pytest.fixture(
    scope="module",
    params=[
        ("u += v;", "vec3", "vec2"),
        ("v -= u;", "vec2", "vec3"),
        ("values[i] *= u;", "vec2", "vec3"),
        ("v.xy /= v;", "vec3", "vec2"),
        ("f = (u += v).x;", "vec3", "vec2"),
        ("f = (u + v).x;", "vec3", "vec2"),
        ("f = (v - u).y;", "vec2", "vec3"),
        ("f = (vec4(v, f) * v).z;", "vec3", "vec4"),
        ("f = (u / v).x;", "vec3", "vec2"),
        ("f = (u + u + v).x;", "vec3", "vec2"),
        ("ivec2 a = ivec2(1); a %= ivec3(2);", "ivec3", "ivec2"),
        ("ivec2 a = ivec2(1); a |= ivec3(2);", "ivec3", "ivec2"),
        ("ivec2 a = ivec2(1); a >>= ivec3(2);", "ivec3", "ivec2"),
        ("int x = (ivec2(1) & ivec3(2)).x;", "ivec3", "ivec2"),
        ("int x = (ivec2(1) << ivec3(2)).x;", "ivec3", "ivec2"),
        ("int x = ((ivec2(1) | 2) ^ ivec3(1)).x;", "ivec3", "ivec2"),
        ("int x = (ivec2(1) >> ivec3(2)).x;", "ivec3", "ivec2"),
        ("int x = ((ivec2(1) << 1u) & ivec3(1)).x;", "ivec3", "ivec2"),
        ("uint x = ((uvec2(1) >> 1) | uvec3(1)).x;", "uvec3", "uvec2"),
        ("f += v;", "vec3", "float"),
    ],
)
def invalid_shader(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("arithmetic") / "invalid.cgl"
    body, source, target = request.param
    path.write_text(program(body))
    return path, source, target


def test_arithmetic_requires_matching_vector_widths(invalid_shader):
    path, source, target = invalid_shader
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(path.read_text())
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-conversion"
    )
    assert (error.value.source_type, error.value.target_type) == (source, target)
    assert error.value.conversion_reason == (
        "vector-to-scalar" if target == "float" else "vector-width-mismatch"
    )


def test_arithmetic_error_precedes_codegen(invalid_shader, monkeypatch):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail("lossy arithmetic reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    path, source, target = invalid_shader
    for backend in (
        "cuda",
        "directx",
        "gles",
        "hip",
        "metal",
        "mojo",
        "opencl",
        "opengl",
        "rust",
        "slang",
        "vulkan",
        "webgl",
        "wgsl",
    ):
        with pytest.raises(TranslationDiagnostic) as error:
            crosstl.translate(path, backend=backend, format_output=False)
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-invalid-conversion"
        ), backend
        assert (error.value.source_type, error.value.target_type) == (
            source,
            target,
        ), backend


@pytest.mark.parametrize(
    "body",
    [
        "u += f; v *= f; values[i] = f + v;",
        "u += v.xy; v.xy /= u; values[i] = vec3(u, f);",
        "ivec2 a = ivec2(1); a <<= 2; a &= ivec2(7);",
        "ivec2 a = ivec2(1); a >>= 1u; a ^= (a << 2) | a;",
        "mat2 m = mat2(1.0); u *= m; u += m * u;",
        "mat2x3 m = mat2x3(1.0); v += m * u; u += v * m;",
        "u += imageLoad(img, ivec2(0));",
        "{ vec2 v = u; u += v; } values[i] += v;",
    ],
)
def test_keep_broadcasts_matching_shapes_and_contextual_widths(body):
    crosstl.check(program(body, "image2D img;"))


def test_overloads_can_return_different_vector_widths():
    crosstl.check(
        program(
            "v += pick(v); u += pick(u); f = (u + pick(u)).x;",
            """vec2 pick(vec2 a) { return a; }
            vec3 pick(vec3 a) { return a; }""",
        )
    )


@pytest.mark.parametrize(
    "example",
    ["compute/ParticleSimulation.cgl", "gpu_computing/MatrixMultiplication.cgl"],
)
def test_shipped_arithmetic(example):
    crosstl.check((Path(__file__).parents[2] / "examples" / example).read_text())
