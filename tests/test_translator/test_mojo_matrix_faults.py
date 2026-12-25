"""Mojo output of constructs that other languages' sources bring."""

import crosstl

COMPUTE = """
shader Mojo {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<float> f @binding(0);
        RWStructuredBuffer<int> s @binding(1);
        RWStructuredBuffer<uint64_t> w @binding(2);
        void main() {{
            {body}
        }}
    }}
}}
"""


def translate(tmp_path, body):
    path = tmp_path / "shader.cgl"
    path.write_text(COMPUTE.format(body=body))
    return crosstl.translate(str(path), backend="mojo", format_output=False)


def test_a_local_does_not_hide_the_power_helper(tmp_path):
    code = translate(
        tmp_path, "float power = f[0]; f[1] = pow(power, 2.5) + pow(power, 3.5);"
    )
    assert "var power_: Float32" in code
    assert "power(power_, 2.5)" in code


def test_pow_takes_doubles(tmp_path):
    code = translate(tmp_path, "double d = double(f[0]); f[1] = float(pow(d, d));")
    assert "def power(a: Float64, b: Float64) -> Float64:" in code


def test_bit_positions_of_a_vector_are_a_vector(tmp_path):
    body = "ivec3 v = ivec3(s[0], s[1], s[2]); ivec3 r = min(findLSB(v), ivec3(5)); s[3] = r.x + r.y + r.z;"
    assert "_crossgl_vec3_splat" not in translate(tmp_path, body)


def test_a_vector_shift_count_takes_the_type_of_the_value(tmp_path):
    body = "ivec2 v = ivec2(s[0], s[1]); uvec2 n = uvec2(1u, 2u); v = v << n; s[2] = v.x + v.y;"
    assert "<< (n).cast[DType.int32]()" in translate(tmp_path, body)


def test_a_nested_array_constructor_is_a_nested_tuple(tmp_path):
    body = "float a[2][3] = float[2][3](float[3](1.0, 2.0, 3.0), float[3](4.0, 5.0, 6.0)); f[0] = a[s[0]][2];"
    code = translate(tmp_path, body)
    assert (
        "= StaticTuple[StaticTuple[Float32, 3], 2](StaticTuple[Float32, 3](1.0" in code
    )


def test_atomics_take_64_bit_integers(tmp_path):
    assert "Atomic[UInt64]" in translate(tmp_path, "atomicMax(w[0], w[1]);")
