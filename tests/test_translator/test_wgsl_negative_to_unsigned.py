"""WGSL output converts a negative integer literal to ``u32`` as an ``i32``, keeping its bits (#3686).

WGSL reads ``-1`` as an abstract integer, and ``u32(-1)`` converts its value, which ``u32`` cannot represent,
so naga rejects it. GLSL output's ``uint(-1)`` is 4294967295, as ``u32(-1i)`` is.
"""

import shutil
import subprocess
import textwrap

import crosstl

PROGRAM = textwrap.dedent("""
    shader Probe {
        struct U { uint u; float w; };
        buffer float values[];
        compute {
            layout(local_size_x = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = values[i];
                %s
            }
        }
    }
""")


def translate(tmp_path, body):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % body)
    output = crosstl.translate(str(path), backend="wgsl", format_output=False)
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(output)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


def test_negative_literal_assigned_to_uint_is_an_i32(tmp_path):
    output = translate(
        tmp_path,
        "uint u = -1; U s = U(-1, x); values[i] = float(u) + float(s.u) + s.w;",
    )
    assert "var u: u32 = u32(-1i);" in output
    assert "var s: U = U(u32(-1i), x);" in output
    assert "u32(-1)" not in output


def test_explicit_uint_conversion_of_a_negative_literal_is_an_i32(tmp_path):
    output = translate(tmp_path, "uint u = uint(-7); values[i] = float(u);")
    assert "var u: u32 = u32(-7i);" in output


def test_negative_literal_in_a_brace_initializer_is_an_i32(tmp_path):
    output = translate(
        tmp_path,
        "U s = {-1, x}; U t[2] = {{-2, x}, {3, x}}; "
        "values[i] = float(s.u) + float(t[0].u);",
    )
    assert "var s: U = U(u32(-1i), x);" in output
    assert "array<U, 2>(U(u32(-2i), x), U(u32(3), x))" in output


def test_other_conversions_to_uint_are_unchanged(tmp_path):
    output = translate(
        tmp_path,
        "int k = -1; uint w = k; uint v = 3; values[i] = float(w) + float(v);",
    )
    assert "var w: u32 = u32(k);" in output
    assert "var v: u32 = u32(3);" in output


def test_negative_literal_splat_to_a_uint_vector_is_an_i32(tmp_path):
    # The vector splat path used to write vec3<u32>(u32(-1)), which naga rejects (#4504).
    output = translate(
        tmp_path,
        "uvec3 w = -1; uvec3 u = uvec3(i); u = -2; u &= -1; u += -1; u |= -3; "
        "u -= -4; u ^= -5; values[i] = float(u.x + w.y);",
    )
    assert "var w: vec3<u32> = vec3<u32>(u32(-1i));" in output
    assert "u = vec3<u32>(u32(-2i));" in output
    assert "u &= vec3<u32>(u32(-1i));" in output
    assert "u += vec3<u32>(u32(-1i));" in output
    assert "u |= vec3<u32>(u32(-3i));" in output
    assert "u -= vec3<u32>(u32(-4i));" in output
    assert "u ^= vec3<u32>(u32(-5i));" in output
    assert "u32(-1)" not in output


def test_non_negative_literal_splat_to_a_uint_vector_is_unchanged(tmp_path):
    output = translate(
        tmp_path, "uvec2 u = 3; ivec2 s = -1; values[i] = float(u.x) + float(s.y);"
    )
    assert "var u: vec2<u32> = vec2<u32>(u32(3));" in output
    assert "var s: vec2<i32> = vec2<i32>(-1);" in output


def test_a_call_on_negative_literals_is_an_i32(tmp_path):
    output = translate(
        tmp_path, "uint u = uint(min(-1, 12)); values[i] = float(u & 7u) + x;"
    )
    assert "u32(i32(min(-1, 12)))" in output
