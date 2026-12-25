"""WGSL output converts a shader-scope initializer to the declared type (#3711).

``const uint B = A;`` with an ``int`` constant ``A`` used to be written ``const B: u32 = A;``. WGSL has no implicit
conversion between concrete types, so naga rejects it. A local declaration was already converted.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl

PROGRAM = textwrap.dedent("""
    shader Probe {
        const int A = 1;
        const float H = 2.5;
        %s
        buffer float* outp;
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main() {
                outp[gl_GlobalInvocationID.x] = float(%s);
            }
        }
    }
""")


def translate(tmp_path, declaration, value="V"):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % (declaration, value))
    output = crosstl.translate(str(path), backend="wgsl", format_output=False)
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(output)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


@pytest.mark.parametrize(
    "declaration, value, expected",
    [
        ("const uint V = A;", "V", "const V: u32 = u32(A);"),
        ("const float V = A;", "V", "const V: f32 = f32(A);"),
        ("const int V = H;", "V", "const V: i32 = i32(H);"),
        ("const bool V = A;", "V", "const V: bool = bool(A);"),
        ("const uint V = -1;", "V", "const V: u32 = u32(-1i);"),
        ("const vec2 V = ivec2(1, 2);", "V.y", "const V: vec2<f32> = vec2<f32>("),
        ("const vec3 V = H;", "V.z", "const V: vec3<f32> = vec3<f32>(H);"),
        ("uint V = A;", "V", "var<private> V: u32 = u32(A);"),
    ],
)
def test_shader_scope_initializer_is_converted(tmp_path, declaration, value, expected):
    assert expected in translate(tmp_path, declaration, value)


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("const int V = A;", "const V: i32 = A;"),
        ("const float V = 1.5;", "const V: f32 = 1.5;"),
        ("const uint V = 3u;", "const V: u32 = 3u;"),
        ("const float V = H * 2.0;", "const V: f32 = (H * 2.0);"),
    ],
)
def test_initializer_of_the_declared_type_is_unchanged(tmp_path, declaration, expected):
    assert expected in translate(tmp_path, declaration)
