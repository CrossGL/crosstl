"""Reads and updates of matrix and array members that WGSL stage structures hold as one field per element."""

import shutil
import subprocess

import crosstl

PROGRAM = """shader P {{
    struct VSOut {{
        vec4 position @ gl_Position;
        {member}
    }}
    int bump(inout int c) {{ c += 1; return c - 1; }}
    vertex {{
        VSOut main(vec2 p @ POSITION) {{
            VSOut o;
            o.position = vec4(p, 0.0, 1.0);
            {body}
            return o;
        }}
    }}
}}
"""


def _wgsl(tmp_path, member, body):
    source = tmp_path / "stage.cgl"
    source.write_text(PROGRAM.format(member=member, body=body), encoding="utf-8")
    output = crosstl.translate(str(source), backend="wgsl")
    if shutil.which("naga"):
        path = tmp_path / "stage.wgsl"
        path.write_text(output, encoding="utf-8")
        result = subprocess.run(["naga", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    return output


def test_matrix_member_update_runs_in_the_continuing_block(tmp_path):
    output = _wgsl(
        tmp_path,
        "mat2 m @ TEXCOORD0;",
        "mat2 n = mat2(p.x, 1.0, 2.0, p.y); o.m = mat2(1.0);"
        " for (int i = 0; i < 3; o.m = o.m * n) { i++; }",
    )
    continuing = output[output.index("continuing {") :]
    assert "(mat2x2<f32>(o.m_0, o.m_1) * n)" in continuing
    assert "o.m_1 = " in continuing


def test_matrix_column_and_component_writes_name_their_field(tmp_path):
    output = _wgsl(
        tmp_path, "mat2 m @ TEXCOORD0;", "o.m = mat2(1.0); o.m[1] = p; o.m[0].y = p.x;"
    )
    assert "o.m_1 = p;" in output
    assert "o.m_0.y = p.x;" in output


def test_array_index_with_side_effects_runs_once(tmp_path):
    output = _wgsl(
        tmp_path,
        "float a[3] @ TEXCOORD0;",
        "o.a[0] = 1.0; o.a[1] = 2.0; o.a[2] = 3.0; int k = 1; float r = o.a[bump(k)]; o.position.x = r;",
    )
    assert output.count("bump(&k)") == 1


def test_array_index_without_side_effects_keeps_the_selects(tmp_path):
    output = _wgsl(
        tmp_path,
        "float a[2] @ TEXCOORD0;",
        "o.a[0] = 1.0; o.a[1] = 2.0; int k = int(p.x); o.position.x = o.a[k];",
    )
    assert "select(o.a_0, o.a_1, (k == 1))" in output
