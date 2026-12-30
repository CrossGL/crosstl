"""``++`` and ``--`` of GLSL buffer block elements, in the generated HLSL.

HLSL holds a GLSL buffer block as a ``RWByteAddressBuffer``, so an element of it is a ``Load`` call, which is no
l-value: ``counter++`` became ``b0.Load(0)++`` and ``values[i]--`` became ``asfloat(b1.Load((i * 4)))--``, which DXC
rejects ("expression is not assignable"). An increment or decrement whose value is discarded is now the compound
assignment ``+= 1`` or ``-= 1``, which the buffer block store writes. See
:mod:`crosstl.translator.codegen.hlsl_buffer_block_increments`.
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
layout(std430, binding = 0) buffer B0 { uint counter; float level; };
layout(std430, binding = 1) buffer B1 { float values[]; };
layout(std430, binding = 2) buffer B2 { S items[]; };
layout(std430, binding = 3) buffer B3 { vec4 vs[]; };
layout(std430, binding = 4) buffer B4 { uint hits[]; };
layout(std430, binding = 5) buffer B5 { int signed_hits[]; };
"""

STATEMENTS = HEADER + """
void main() {
    uint i = gl_GlobalInvocationID.x;
    counter++;
    --level;
    values[i]++;
    hits[i]--;
    items[i].w++;
    vs[i]++;
    vs[i].y--;
    signed_hits[i]++;
}
"""


def _translate(tmp_path, source, name="probe.comp"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _main(body):
    return (
        HEADER + "void main() {\n    uint i = gl_GlobalInvocationID.x;\n" + body + "}\n"
    )


def test_no_load_is_incremented(tmp_path):
    code = _translate(tmp_path, STATEMENTS)
    assert not re.search(r"\+\+\s*\w+\.Load|--\s*asfloat\(", code), code
    assert not re.search(r"Load\d?\([^;]*\)\)?(\.\w+)?(\+\+|--)", code), code


def test_increments_store_through_the_buffer(tmp_path):
    code = _translate(tmp_path, STATEMENTS)
    assert "b0.Store(0, (b0.Load(0) + 1));" in code
    assert "b0.Store(4, asuint((asfloat(b0.Load(4)) - 1)));" in code
    assert "b1.Store((i * 4), asuint((asfloat(b1.Load((i * 4))) + 1)));" in code
    assert "b4.Store((i * 4), (b4.Load((i * 4)) - 1));" in code
    assert (
        "b2.Store((i * 32 + 16), asuint((asfloat(b2.Load((i * 32 + 16))) + 1)));"
        in code
    )
    assert "b3.Store4((i * 16), asuint((asfloat(b3.Load4((i * 16))) + 1)));" in code
    assert (
        "b3.Store((i * 16 + 4), asuint((asfloat(b3.Load((i * 16 + 4))) - (1))));"
        in code
    )
    # A signed increment is already a wrapping assignment when it reaches the generator.
    assert (
        "b5.Store((i * 4), asuint(int((uint(asint(b5.Load((i * 4)))) + 1u))));" in code
    )


def test_increment_with_a_used_value_is_moved_in_front(tmp_path):
    source = _main("    float before = values[i]++;\n    values[i + 1u] = before;\n")
    code = _translate(tmp_path, source)
    load = code.index("float prior_value_0 = asfloat(b1.Load((i * 4)));")
    store = code.index("b1.Store((i * 4), asuint(float((prior_value_0 + 1.0))));")
    assert load < store < code.index("float before = prior_value_0;")


def test_conditional_increment_runs_in_its_branch_only(tmp_path):
    source = _main(
        "    float before = i > 1u ? values[i]++ : 0.0;\n    values[i + 1u] = before;\n"
    )
    code = re.sub(r"\s+", "", _translate(tmp_path, source))
    assert (
        "if(i>1u){floatprior_value_0=asfloat(b1.Load((i*4)));"
        "b1.Store((i*4),asuint(float((prior_value_0+1.0))));chosen_0=prior_value_0;}"
        "else{chosen_0=0.0;}floatbefore=chosen_0;"
    ) in code


def test_increment_with_side_effects_is_refused(tmp_path):
    # values[j++]++ would store to the element after the one it loads if the index were written twice.
    source = _main("    uint j = i;\n    values[j++]++;\n")
    with pytest.raises(BufferBlockUnsupportedError, match="side effect"):
        _translate(tmp_path, source)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
def test_dxc_compiles_the_increments(tmp_path, spirv):
    shader = tmp_path / "probe.hlsl"
    shader.write_text(_translate(tmp_path, STATEMENTS), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "cs_6_0", "-E", "CSMain", str(shader)]
    command += ["-spirv"] if spirv else []
    command += ["-Fo", str(tmp_path / "probe.bin")]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
