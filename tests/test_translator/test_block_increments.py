"""Steps and loop updates of GLSL buffer block members on targets that hold a block as bytes."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.buffer_block_diagnostics import (
    BufferBlockUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values, run_code

SOURCE = """#version 450
layout(local_size_x = 1) in;
struct Cell { uint n; uint words[3]; };
layout(std430, binding = 0) buffer Data {
    uint n;
    float f;
    vec3 v;
    mat3 m;
    %s
} b;
float changes(inout float x) { x += 1.0; return x; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    %s
}
"""


def _translate(tmp_path, statement, target):
    path = tmp_path / "shader.comp"
    last = "Cell cells[];" if "cells" in statement else "vec4 items[];"
    path.write_text(SOURCE % (last, statement))
    return crosstl.translate(str(path), backend=target, format_output=False)


def _flat(code):
    return re.sub(r"\s+", "", code)


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("b.n++;", "b.Store(0,(b.Load(0)+1));"),
        (
            "b.items[b.n++] = vec4(1.0);",
            "uintprior_value_0=b.Load(0);b.Store(0,uint((prior_value_0+1u)));b.Store4((80+prior_value_0*16),",
        ),
        (
            "b.cells[i].words[b.cells[i].n++] = 7u;",
            "uintprior_value_0=b.Load((80+i*16));",
        ),
        (
            "uint k = --b.n;",
            "uintstepped_value_0=uint((b.Load(0)-1u));b.Store(0,stepped_value_0);uintk=stepped_value_0;",
        ),
        (
            "if (b.n++ == 3u) { i = 0u; }",
            "b.Store(0,uint((prior_value_0+1u)));if(prior_value_0==3u)",
        ),
        ("for (; i < 3u; b.n++) { i++; }", "(i<3u);b.Store(0,(b.Load(0)+1)))"),
    ],
)
def test_hlsl_loads_and_stores_the_element(tmp_path, statement, expected):
    assert expected in _flat(_translate(tmp_path, statement, "directx"))


MOVED = [
    "b.f = float(b.n++ + b.n);",
    "b.f = b.v.x++ + b.v.yx.y;",
    "b.f = i < 1u ? float(b.n++) : 7.0; b.v.x = i > 1u ? float(b.n++) : 7.0;",
    "bool k = i < 1u && b.n++ < 1u; bool l = i > 1u && b.n++ > 1u; b.f = k && !l ? 3.0 : 4.0;",
    "while (b.n++ < 3u) { b.f += 2.0; }",
    "float x = 1.0; x = changes(x) + float(b.n++); b.f = x;",
    "do { b.f += 1.0; if (b.f < 3.0) b.f += 0.5; } while (b.n++ < 3u);",
    "b.f = float(next() * 10u + b.n++); b.v.x = float(b.n++ * 10u + next());",
    "b.v.y = b.v.x = 5.0; b.m[1][2] = (b.f = 3.0) + b.f;",
]


@pytest.mark.parametrize("target", ["directx", "slang", "vulkan", "opengl", "wgsl"])
@pytest.mark.parametrize("statement", MOVED)
def test_a_step_inside_an_expression_keeps_its_order(tmp_path, statement, target):
    source = (SOURCE % ("vec4 items[];", statement)).replace(
        "void main()", "uint next() { b.n += 3u; return b.n; }\nvoid main()"
    )
    buffers = [("f", [0.0] * 4 + [1.0, 2.0, 3.0] + [0.0] * 17)]
    expected = run_code(tmp_path, "glsl", source, buffers, 1)
    assert expected != [buffers[0][1]]
    dx_layout = target == "directx"
    assert (
        kernel_values(tmp_path, source, target, buffers, 1, ".comp", dx_layout)
        == expected
    )


@pytest.mark.parametrize("statement", MOVED)
def test_metal_moves_a_step_out_of_its_expression(tmp_path, statement):
    code = _flat(_translate(tmp_path, statement.replace("next()", "i"), "metal"))
    assert "++" not in code and "=(*reinterpret_cast<deviceuint*>(b+0))=" not in code


@pytest.mark.parametrize("target", ["directx", "metal", "slang"])
def test_refuses_a_step_that_cannot_move(tmp_path, target):
    statement = "do { if (b.f > 2.0) continue; b.f += 1.0; } while (b.n++ < 3u);"
    with pytest.raises(Exception, match="increment") as raised:
        _translate(tmp_path, statement, target)
    assert target == "slang" or isinstance(raised.value, BufferBlockUnsupportedError)


def test_metal_never_steps_a_value_it_only_read(tmp_path):
    statement = (
        "b.n++; b.f--; b.v.y++; b.v--; b.m[1]++; uint k = b.n--; b.m++; b.m -= 2.0;"
    )
    code = _flat(_translate(tmp_path, statement, "metal"))
    assert "++;" not in code and "--;" not in code and "--(" not in code
    assert "__crossgl_add_float3x3_float(" in code
    assert "__crossgl_sub_float3x3_float(" in code


def test_metal_steps_a_local_matrix(tmp_path):
    code = _flat(_translate(tmp_path, "mat3 l = b.m; l++; --l; b.m = l;", "metal"))
    assert "l=__crossgl_add_float3x3_float(l,1.0);" in code
    assert "l=__crossgl_sub_float3x3_float(l,1.0);" in code


def test_metal_runs_a_vector_update_before_the_next_test(tmp_path):
    statement = "for (uint k = 0u; k < 3u; b.v += vec3(1.0)) { if (i == k++) continue; b.f += 1.0; }"
    code = _flat(_translate(tmp_path, statement, "metal"))
    assert (
        "boolfirst_pass_0=true;for(uintk=0u;;){if(first_pass_0){first_pass_0=false;}else{"
        in code
    )
    assert "}if(!(k<3u)){break;}" in code


def test_slang_update_has_no_semicolon(tmp_path):
    code = _flat(
        _translate(tmp_path, "for (; i < 3u; b.v += vec3(1.0)) { i++; }", "slang")
    )
    assert ";)" not in code.replace("(;", "")


@pytest.mark.skipif(shutil.which("slangc") is None, reason="slangc unavailable")
def test_slang_output_compiles(tmp_path):
    statement = (
        "b.items[b.n++] = vec4(1.0); b.v--; b.m[1]++; b.v.x++; "
        "for (; i < 3u; b.v += vec3(1.0)) { i++; }"
    )
    output = tmp_path / "out.slang"
    output.write_text(_translate(tmp_path, statement, "slang"))
    result = subprocess.run(
        ["slangc", str(output), "-target", "spirv", "-entry", "main"]
        + ["-stage", "compute", "-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
