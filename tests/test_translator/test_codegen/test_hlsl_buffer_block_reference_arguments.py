"""GLSL buffer block elements passed to ``out`` and ``inout`` parameters, in the generated HLSL.

HLSL holds a GLSL buffer block as a ``RWByteAddressBuffer``, so an element of it is a ``Load`` call, which an
``out`` or ``inout`` parameter cannot bind: ``grow(asfloat(b1.Load(i * 4)), 3)`` made DXC report "no matching
function for call to 'grow'". The element is now copied into a local, the call takes the local, and the local is
stored back after the call (GLSL 4.60 section 6.1.1). See
:mod:`crosstl.translator.codegen.hlsl_buffer_block_reference_arguments`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.buffer_block_diagnostics import (
    BufferBlockUnsupportedError,
)

HEADER = """#version 460
layout(local_size_x = 4) in;
struct S { vec4 v; float w; };
layout(std430, binding = 0) buffer B0 { int iin[]; };
layout(std430, binding = 1) buffer B1 { float outp[]; };
layout(std430, binding = 2) buffer B2 { S items[]; };
layout(std430, binding = 3) buffer B3 { vec4 vs[]; };
layout(std430, binding = 4) buffer B4 { mat3 ms[]; };
layout(std430, binding = 5) readonly buffer B5 { float ro[]; };
void grow(inout float x, int k) { x = x * 2.0 + float(k); }
void setv(out vec4 v, float s) { v = vec4(s); }
void bump(inout S s) { s.w += 1.0; s.v.y = 3.0; }
void g3(inout vec3 v) { v += vec3(1.0, 2.0, 3.0); }
float twice(inout float x) { x *= 2.0; return x + 1.0; }
"""

STATEMENTS = HEADER + """
void main() {
    uint i = gl_GlobalInvocationID.x;
    outp[i] = float(iin[i]) * 0.5;
    grow(outp[i], iin[i]);
    if (iin[i] > 0)
        grow(outp[i], 3);
    for (int j = 0; j < 2; ++j)
        grow(outp[i + uint(j)], j);
    setv(vs[i], 2.0);
    grow(items[i].w, 1);
    grow(items[i].v.x, 2);
    bump(items[i]);
    grow(vs[i].z, 4);
    g3(ms[i][1]);
    grow(ms[i][2].y, 1);
    float t = twice(outp[i]);
    outp[i] = twice(outp[i]);
    outp[i + 1u] += t;
}
"""


def _translate(tmp_path, source, name="probe.comp"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _main(source, body):
    return (
        source + "void main() {\n    uint i = gl_GlobalInvocationID.x;\n" + body + "}\n"
    )


def test_inout_element_is_copied_around_the_call(tmp_path):
    code = _translate(tmp_path, STATEMENTS)
    assert "grow(asfloat(" not in code
    assert "twice(asfloat(" not in code
    load = code.index("float __crossgl_reference_0 = asfloat(b1.Load(")
    call = code.index("grow(__crossgl_reference_0, ", load)
    store = code.index("b1.Store(", call)
    assert "asuint(__crossgl_reference_0)" in code[store : code.index(";", store)]


def test_out_element_is_not_loaded(tmp_path):
    code = _translate(tmp_path, STATEMENTS)
    line = next(
        line for line in code.splitlines() if "setv(__crossgl_reference_" in line
    )
    temporary = line.split("(")[1].split(",")[0]
    assert f"float4 {temporary};" in code
    assert f"b3.Store4(" in code


def test_assigned_call_result_follows_the_copy_back(tmp_path):
    # outp[i] = twice(outp[i]): the call returns and copies back before the assignment.
    code = _translate(tmp_path, STATEMENTS)
    result = code.index("float returned_value_0 = twice(")
    copy_back = code.index("b1.Store(", result)
    assignment = code.index("asuint(returned_value_0)", copy_back)
    assert result < copy_back < assignment


def test_call_in_an_expression_copies_back_before_the_expression(tmp_path):
    source = _main(HEADER, "    float y = 1.0 + twice(outp[i]);\n    outp[i] = y;\n")
    code = _translate(tmp_path, source)
    result = code.index("float returned_value_0 = twice(")
    copy_back = code.index("b1.Store(", result)
    use = code.index("float y = (1.0 + returned_value_0);", copy_back)
    assert result < copy_back < use


def test_argument_with_side_effects_runs_before_the_copy_in(tmp_path):
    source = _main(HEADER, "    int k = 0;\n    grow(outp[i], k++);\n")
    code = _translate(tmp_path, source)
    step = re.search(r"int (operand_\d+) = [^;]*\bk\b[^;]*;", code)
    call = re.compile(r"\bgrow\(\w+, %s\);" % step[1]).search(code, step.end())
    assert "b1.Load(" in code[step.end() : call.start()]


@pytest.mark.parametrize("update", ("k += int(twice(outp[i]))", "grow(outp[i], k++)"))
def test_calls_in_a_loop_update_run_between_the_passes(tmp_path, update):
    source = _main(HEADER, f"    for (int k = 0; k < 9; {update}) {{ }}\n")
    code = " ".join(_translate(tmp_path, source).split())
    assert "bool first_pass_0 = true; for (int k = 0; ; )" in code
    assert re.search(r"if \(first_pass_0\) \{ first_pass_0 = false; \} else \{", code)


def test_readonly_block_element_stays_refused(tmp_path):
    source = _main(HEADER, "    grow(ro[i], 1);\n")
    with pytest.raises(BufferBlockUnsupportedError, match="readonly"):
        _translate(tmp_path, source)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
def test_dxc_compiles_the_copied_arguments(tmp_path, spirv):
    shader = tmp_path / "probe.hlsl"
    shader.write_text(_translate(tmp_path, STATEMENTS), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "cs_6_0", "-E", "CSMain", str(shader)]
    command += ["-spirv"] if spirv else []
    command += ["-Fo", str(tmp_path / "probe.bin")]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
