"""WGSL and Slang output read a constant block at the offsets of the layout it declares.

WGSL and slangc lay a uniform block out by their own rules, which place the members of a Metal ``constant`` struct, of
a ``scalar`` or ``std430`` block and of an HLSL ``cbuffer`` elsewhere. The generators read such a block from its 16-byte
registers.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import vulkan_environment
from tools.coverage import execution, lowering

MEMBERS = """float x;
        vec3 v;
        float t[2];
        mat2 m;
        In s[2];
        uint n;"""
BLOCK = """shader Layouts {
    struct In { float a; vec2 b; };
    HEAD {
        MEMBERS
    };
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* results;
        float inner(uint i) { return PREFIXs[i].b.y; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            results[0] = PREFIXx;
            results[1] = PREFIXv.z;
            results[2] = PREFIXt[i + 1];
            results[3] = PREFIXm[1][0];
            results[4] = (PREFIXm * vec2(1.0, 2.0)).y;
            results[5] = inner(i + 1);
            results[6] = PREFIXs[0].a;
            results[7] = float(PREFIXn);
        }
    }
}
"""
# The offsets of x, v, t[0], t[1], the columns of m, the a and b of s[0] and s[1], and n: MSL 3.2 section 2.2, GLSL
# 4.60 section 7.6.2.2, GL_EXT_scalar_block_layout and the packing rules for HLSL constant variables.
OFFSETS = {
    "metal": (0, 16, 32, 36, 40, 48, 56, 64, 72, 80, 88),
    "std430": (0, 16, 28, 32, 40, 48, 56, 64, 72, 80, 88),
    "scalar": (0, 4, 16, 20, 24, 32, 40, 44, 52, 56, 64),
    "hlsl_cbuffer": (0, 4, 16, 32, 48, 64, 80, 84, 96, 100, 108),
}
VALUES = ((1.5,), (2.0, 3.0, 4.0), (5.0,), (6.0,), (7.0, 8.0), (9.0, 10.0))
VALUES += ((11.0,), (12.0, 13.0), (14.0,), (15.0, 16.0))
EXPECTED = [1.5, 4.0, 6.0, 9.0, 28.0, 16.0, 11.0, 17.0]
FORMS = {
    "cbuffer": ("cbuffer Block @binding(1) @buffer_layout({0})", ""),
    "reference": ("struct Block", "block."),
}


def _program(layout, form):
    head, prefix = FORMS[form]
    text = BLOCK.replace("HEAD", head.format(layout)).replace("MEMBERS", MEMBERS)
    if form == "reference":
        text = text.replace(
            "    compute {",
            f"    ConstantBuffer<Block> block @binding(1) @buffer_layout({layout});\n    compute {{",
        )
    return text.replace("PREFIX", prefix)


def _bytes(layout):
    data = bytearray(128)
    offsets = OFFSETS[layout]
    for offset, value in zip(offsets, VALUES):
        struct.pack_into(f"<{len(value)}f", data, offset, *value)
    struct.pack_into("<I", data, offsets[-1], 17)
    return bytes(data)


def _run(tmp_path, target, code, block):
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly, encoding="utf-8")
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    runtime = provision("vulkan-lavapipe")
    env = dict(runtime.env or {})
    if not (
        runtime.available
        and runtime.mode == "host"
        and env.get("CROSSTL_CONFORMANCE_VKRUN")
    ):
        pytest.skip("no host lavapipe with vkrun")
    host, results = tmp_path / "block.bin", tmp_path / "results.bin"
    host.write_bytes(block)
    results.write_bytes(bytes(4 * len(EXPECTED)))
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            *("1", "1", "1"),
            f"0:inout:{results}",
            f"1:uniform:{host}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return list(struct.unpack(f"<{len(EXPECTED)}f", results.read_bytes()))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("layout", OFFSETS)
@pytest.mark.parametrize("target", ("wgsl", "slang"))
def test_members_are_read_from_their_bytes(tmp_path, target, layout, form):
    path = tmp_path / "layouts.cgl"
    path.write_text(_program(layout, form), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not shutil.which("spirv-as") or not lowering.can_lower(target):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    assert _run(tmp_path, target, code, _bytes(layout)) == EXPECTED


METAL = """#include <metal_stdlib>
using namespace metal;
struct Params { float3 a; float b; };
float sum(constant Params& p) { return p.a.z + p.b; }
kernel void first(constant Params& params [[buffer(1)]], device float* out [[buffer(0)]]) { out[0] = sum(params); }
kernel void second(constant float& scale [[buffer(2)]], device float* out [[buffer(0)]]) { out[0] = scale; }
"""


def test_an_entry_loads_only_the_blocks_it_reads(tmp_path):
    path = tmp_path / "kernels.metal"
    path.write_text(METAL, encoding="utf-8")
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    bodies = re.split(r"\bvoid (first|second)\(", code)
    entries = dict(zip(bodies[1::2], bodies[2::2]))
    assert "__crossgl_load_params_block();" in entries["first"]
    assert "__crossgl_load" not in entries["second"]


SHARED_NAME = """#include <metal_stdlib>
using namespace metal;
struct First { float3 a; float b; };
struct Second { float3 c; float d; float e; };
kernel void first(constant First& args [[buffer(1)]], device float* out [[buffer(0)]]) { out[0] = args.a.z + args.b; }
kernel void second(constant Second& args [[buffer(1)]], device float* out [[buffer(0)]]) { out[0] = args.c.x + args.e; }
"""


@pytest.mark.parametrize(
    ("target", "binding"),
    (
        ("wgsl", r"@binding\(1\)\s+var<uniform>"),
        ("slang", r"vk::binding\(1, 0\)\]\] cbuffer"),
        ("vulkan", r"OpDecorate %\S+ Binding 1\b"),
    ),
)
def test_entries_may_name_different_blocks_alike(tmp_path, target, binding):
    path = tmp_path / "kernels.metal"
    path.write_text(SHARED_NAME, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert len(re.findall(binding, code)) == 2, code


def test_packed_vectors_keep_their_offsets(tmp_path):
    path = tmp_path / "packed.metal"
    path.write_text(
        METAL.replace("float3 a; float b;", "float b; packed_float3 a;"),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    assert "params.a = asfloat(__crossgl_params_block_registers[0].yzw);" in code
