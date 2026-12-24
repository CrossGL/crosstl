"""Slang output reads the subgroup built-ins of a compute entry point from its wave intrinsics.

A Metal or WGSL kernel takes them as parameters, and the SPIR-V importer declares them as inputs of the stage. Slang
has a system value for neither form, so each is a local or a direct read of the intrinsic, and no global is left.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void main0(device uint* o [[buffer(0)]], uint count [[simdgroups_per_threadgroup]],
                  ushort group [[simdgroup_index_in_threadgroup]], uint i [[thread_position_in_grid]]) {
    o[i] = count * 16u + uint(group);
}
"""

INPUT = """shader Probe {{
    compute {{
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        uint {name} @input @{name};
        buffer uint* o;
        void main(uvec3 gid @builtin(global_invocation_id)) {{ o[gid.x] = {name}; }}
    }}
}}
"""

FRAGMENT = """shader Probe {
    fragment {
        vec4 main(uint group @gl_SubgroupID) @gl_FragColor { return vec4(float(group)); }
    }
}
"""


def generate(source):
    return SlangCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())


def test_kernel_parameters_become_locals(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(METAL, encoding="utf-8")
    slang = crosstl.translate(str(path), backend="slang", format_output=False)
    assert "uint count = WaveGetNumWaves();" in slang
    assert "group = uint16_t(WaveGetWaveIndex());" in slang
    assert "gl_NumSubgroups" not in slang and "gl_SubgroupID" not in slang


@pytest.mark.parametrize(
    "name, intrinsic",
    [
        ("gl_NumSubgroups", "WaveGetNumWaves()"),
        ("gl_SubgroupID", "WaveGetWaveIndex()"),
        ("gl_SubgroupSize", "WaveGetLaneCount()"),
        ("gl_SubgroupInvocationID", "WaveGetLaneIndex()"),
    ],
)
def test_a_stage_input_leaves_no_global(name, intrinsic):
    slang = generate(INPUT.format(name=name))
    assert f"o[gid.x] = {intrinsic};" in slang
    assert name not in slang


def test_a_fragment_entry_has_no_subgroup_index():
    with pytest.raises(SlangLoweringRefused, match="gl_SubgroupID"):
        generate(FRAGMENT)
