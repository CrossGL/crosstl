"""Calls with the scalar floating-point overload of a geometric built-in."""

import math

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values


def shader(body, helpers=""):
    return f"""shader Geometry {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* inputs;
            buffer float* results;
            void main() {{
                float i = inputs[0];
                float n = inputs[1];
                float eta = inputs[2];
                {body}
            }}
        }}
    }}"""


def wgsl(tmp_path, body, helpers=""):
    path = tmp_path / "geometry.cgl"
    path.write_text(shader(body, helpers))
    return crosstl.translate(path, backend="wgsl", format_output=False)


BODY = """
    results[0] = dot(i, n);
    results[1] = normalize(i);
    results[2] = reflect(i, n);
    results[3] = refract(i, n, eta);
    results[4] = normalize(reflect(i, n));
    results[5] = dot(1.0, 2.0);
    results[6] = normalize(-0.5);
    results[7] = reflect(0.5, 1.0);
    results[8] = refract(-1.0, 1.0, 0.25);
    results[9] = dot(i + n, eta - n);
"""


def test_scalar_calls_have_wgsl_overloads(tmp_path):
    text = wgsl(tmp_path, BODY)
    assert "results[0] = (i * n);" in text
    assert "results[1] = sign(i);" in text
    assert "results[2] = reflect(vec2<f32>(i, 0.0), vec2<f32>(n, 0.0)).x;" in text
    assert "results[3] = refract(vec2<f32>(i, 0.0), vec2<f32>(n, 0.0), eta).x;" in text


@pytest.mark.parametrize("target", ["wgsl", "opengl"])
@pytest.mark.parametrize("i,n,eta", [(0.5, -1, 0.5), (-1, 1, 1), (-0.25, 1, 2)])
def test_scalar_dot_direction_reflection_and_total_internal_reflection(
    tmp_path, target, i, n, eta
):
    dot = i * n
    reflected = i - 2 * dot * n
    k = 1 - eta * eta * (1 - dot * dot)
    refracted = 0 if k < 0 else eta * i - (eta * dot + math.sqrt(k)) * n
    data = [i, n, eta]
    before, after = kernel_values(
        tmp_path,
        shader(BODY),
        target,
        [("f", data), ("f", [-7.0] * 11)],
        1,
        suffix=".cgl",
    )
    assert before == data
    assert after == pytest.approx(
        [
            dot,
            math.copysign(1, i),
            reflected,
            refracted,
            math.copysign(1, reflected),
            2,
            -1,
            -0.5,
            -1,
            (i + n) * (eta - n),
            -7,
        ]
    )


def test_a_nontrivial_argument_is_evaluated_once(tmp_path):
    text = wgsl(
        tmp_path,
        "results[0] = reflect(value(i), value(n));",
        "float value(float x) { return x * 2.0; }",
    )
    assert text.count("value(i)") == text.count("value(n)") == 1


def test_user_overloads_and_vector_calls_are_preserved(tmp_path):
    text = wgsl(
        tmp_path,
        "results[0] = reflect(i, n); results[1] = dot(vec2(i), vec2(n));",
        "float reflect(float x, float y) { return x + y; }",
    )
    assert "reflect_(i, n)" in text
    assert "dot(vec2<f32>(i), vec2<f32>(n))" in text


def test_vector_faceforward_broadcasts_scalar_directions(tmp_path):
    text = wgsl(tmp_path, "vec3 v = vec3(i); results[0] = faceforward(v, n, eta).x;")
    assert "faceForward(v, vec3<f32>(n), vec3<f32>(eta))" in text


def test_scalar_geometry_with_integers_and_side_effects(tmp_path):
    source = shader("""
        int x = int(inputs[0]);
        results[0] = dot(x++, 3);
        results[1] = reflect(float(x++), 1);
        results[2] = refract(float(x++), -1, 1);
        results[3] = x;
        results[4] = normalize(reflect(-1.0, 1));
    """)
    data = [2, 1, 1]
    before, after = kernel_values(
        tmp_path,
        source,
        "wgsl",
        [("f", data), ("f", [-7.0] * 6)],
        1,
        suffix=".cgl",
    )
    assert before == data
    assert after == [6, -3, 4, 5, 1, -7]


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_scalar_directions_decide_the_sign_of_a_vector(tmp_path, target):
    source = shader("""
        vec3 v = vec3(1.0, 2.0, 3.0);
        vec3 p = faceforward(v, i, n);
        vec3 q = faceforward(v, -v, n);
        vec3 r = faceforward(v, i, -v);
        results[0] = p.x;
        results[1] = q.y;
        results[2] = r.z;
    """)
    data = [2.0, -1.0, 0.0]
    before, after = kernel_values(
        tmp_path, source, target, [("f", data), ("f", [0] * 4)], 1, suffix=".cgl"
    )
    assert before == data
    assert after == [1, -2, 3, 0]


def test_discarded_scalar_geometry_keeps_each_effect(tmp_path):
    source = shader("""
        int x = int(inputs[0]);
        dot(float(x++), n);
        normalize(float(x++));
        reflect(float(x++), n);
        refract(float(x++), n, eta);
        results[0] = x;
    """)
    data = [2, 1, 1]
    before, after = kernel_values(
        tmp_path, source, "wgsl", [("f", data), ("f", [-7.0] * 2)], 1, suffix=".cgl"
    )
    assert before == data
    assert after == [6, -7]


def test_a_discarded_user_call_is_unchanged(tmp_path):
    text = wgsl(tmp_path, "reflect(i, n);", "void reflect(float x, float y) {}")
    assert "    reflect_(i, n);" in text
