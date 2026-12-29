"""Whole arrays of WGSL stage structures, which hold one ``@location`` field per element."""

import re
import shutil
import subprocess

import pytest

import crosstl

STRUCTURE = "struct O { float4 at : SV_Position; float2 uv[2] : TEXCOORD0; };\n"


def _translate(tmp_path, stage, source, target="wgsl"):
    path = tmp_path / f"shader.{stage}.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return code


def _validate(tmp_path, code):
    if not shutil.which("naga"):
        pytest.skip("naga is not installed")
    shader = tmp_path / "shader.wgsl"
    shader.write_text(code)
    checked = subprocess.run(
        ["naga", str(shader)], capture_output=True, text=True, check=False
    )
    assert checked.returncode == 0, checked.stderr


def _lines(code):
    return [" ".join(line.split()) for line in code.splitlines()]


def test_whole_arrays_are_read_and_assigned(tmp_path):
    code = _translate(
        tmp_path,
        "vert",
        STRUCTURE + "O main(float4 p : POSITION) { O o; float2 t[2] = { p.xy, p.zw }; "
        "o.at = p; o.uv = t; O q = o; float2 back[2] = q.uv; q.uv[0] += back[1]; return q; }",
    )
    lines = _lines(code)
    assigned = next(i for i, line in enumerate(lines) if line.endswith(" = t;"))
    name = re.fullmatch(r"let (\w+): array<vec2<f32>, 2> = t;", lines[assigned])[1]
    assert lines[assigned + 1 : assigned + 3] == [
        f"o.uv_0 = {name}[0];",
        f"o.uv_1 = {name}[1];",
    ]
    assert (
        "var back: array<vec2<f32>, 2> = array<vec2<f32>, 2>(q.uv_0, q.uv_1);" in lines
    )
    assert "q.uv_0 += back[1];" in lines
    _validate(tmp_path, code)


def test_functions_take_whole_arrays(tmp_path):
    code = _translate(
        tmp_path,
        "vert",
        STRUCTURE + "void fill(inout float2 a[2], float2 b) { a[0] = b; a[1] += b; }\n"
        "float2 sum(float2 a[2]) { return a[0] + a[1]; }\n"
        "O main(float4 p : POSITION) { O o = (O)0; fill(o.uv, p.xy); o.at = float4(sum(o.uv), 0, 1); return o; }",
    )
    assert "sum(array<vec2<f32>, 2>(o.uv_0, o.uv_1))" in code
    _validate(tmp_path, code)


def test_a_constructor_takes_the_members_of_the_source(tmp_path):
    code = _translate(
        tmp_path,
        "vert",
        "struct O { float4 at : SV_Position; float2 uv[2] : TEXCOORD0; float2x3 m : M; };\n"
        "O main(float4 p : POSITION) { O o = (O)0; O q = { p, { p.xy, p.zw }, o.m }; o.uv = q.uv; return o; }",
    )
    assert (
        "    return O(m0, m1[0], m1[1], m2[0], m2[1]" in code[
            code.index("fn crosstl_make_O(") :
        ]
    )
    assert "var o: O = O();" in code
    assert len(re.findall(r"= crosstl_make_O\(", code)) == 1
    _validate(tmp_path, code)


def test_a_fragment_shader_reads_the_whole_input(tmp_path):
    code = _translate(
        tmp_path,
        "frag",
        STRUCTURE + "float2 sum(float2 a[2]) { return a[0] + a[1]; }\n"
        "float4 main(O o) : SV_Target { return float4(sum(o.uv), o.uv[1]); }",
    )
    assert "sum(array<vec2<f32>, 2>(o.uv_0, o.uv_1)), o.uv_1)" in code
    _validate(tmp_path, code)


def test_an_assignment_in_a_loop_header(tmp_path):
    header = STRUCTURE + (
        "O main(float4 p : POSITION) { O o = (O)0; float2 t[2] = { p.xy, p.zw }; "
        "for (LOOP) { t[i] += 1; } o.at = p; return o; }"
    )
    code = _translate(
        tmp_path, "vert", header.replace("LOOP", "int i = 0; i < 2; i++, o.uv = t")
    )
    continuing = code[code.index("continuing") :]
    assert re.search(r"o\.uv_1 = \w+\[1\];", continuing[: continuing.index("return")])
    _validate(tmp_path, code)
