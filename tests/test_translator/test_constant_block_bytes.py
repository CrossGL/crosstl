"""Members of one and two bytes in a Metal ``constant`` struct, read from the bytes that Metal places them at."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.conformance.runtimes import provision
from tools.coverage import execution, lowering

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Args { int n; short r2; short r3; bool flag; uchar k; float f[3]; half h; bool last; float3 v; };
float pick(constant Args& a, int i) { return a.f[i] + float(a.k); }
kernel void k(device float* out [[buffer(0)]], constant Args& args [[buffer(1)]]) {
    out[0] = args.flag ? float(args.r2 * args.r3) : -1.0;
    out[1] = pick(args, args.n);
    out[2] = float(args.h);
    out[3] = args.last ? 1.0 : 0.0;
    Args copy = args;
    out[4] = copy.v.y + args.v.z;
    out[5] = args.f[args.n + 1];
}
"""


def _vulkan():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


# Metal: n 0, r2 4, r3 6, flag 8, k 9, f 12, h 24, last 26, v 32.
MEMBERS = (
    struct.pack("<ihhBBxx3f", 1, -3, 200, 1, 250, 0.5, 1.5, 2.5)
    + struct.pack("<e?x4x", -0.25, True)
    + struct.pack("<3f4x", 7, 8, 9)
)

VECTORS = """#include <metal_stdlib>
using namespace metal;
struct Light { uchar4 colour; half reach; };
struct Args { half3 n[2]; packed_half3 t; ushort f; Light lights[3]; packed_uchar3 last; char s; float2 z; };
kernel void k(device float* out [[buffer(0)]], constant Args& args [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    out[0] = args.n[i + 1].y + args.t.z;
    out[1] = args.lights[i + 2].colour.w + args.lights[1].reach;
    Light light = args.lights[i + 1];
    out[2] = float(uint(light.colour.x) << 1) + light.reach;
    out[3] = args.last.z + args.s;
    out[4] = args.z.y + args.f;
    out[5] = dot(float3(uchar3(args.last)), float3(args.n[0]));
}
"""
# n 0 and 8, t 16, f 22, lights 24, 32 and 40 with reach at byte 4, last 48, s 51, z 56.
VECTOR_MEMBERS = (
    struct.pack("<3e2x3e2x", 1, 2, 3, 4, 5.5, 6)
    + struct.pack("<3eH", 7, 8, 9.25, 40000)
    + b"".join(struct.pack("<4Be2x", *range(k, k + 4), k + 0.5) for k in (10, 200, 250))
    + struct.pack("<3Bb4x2f", 11, 12, 13, -100, 0.5, 1.5)
)

CASES = {
    "scalars": (SOURCE, MEMBERS, (-600.0, 251.5, -0.25, 1.0, 17.0, 2.5)),
    "vectors": (
        VECTORS,
        VECTOR_MEMBERS,
        (14.75, 453.5, 600.5, -87.0, 40001.5, 74.0),
    ),
}


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "wgsl", "slang"))
@pytest.mark.parametrize("case", CASES)
def test_narrow_members_are_read_from_their_bytes(tmp_path, case, target):
    metal, members, expected = CASES[case]
    source = tmp_path / "in.metal"
    source.write_text(metal, encoding="utf-8")
    # OpenGL output gives these members 32 bits by default.
    options = {"narrow_buffer_layout": "source"} if target == "opengl" else {}
    code = crosstl.translate(str(source), target, format_output=False, **options)
    language = {"directx": "hlsl", "opengl": "glsl"}.get(target, target)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    subprocess.run(["spirv-as", str(text), "-o", str(binary)], check=True)
    out, block = tmp_path / "out.bin", tmp_path / "block.bin"
    out.write_bytes(bytes(24))
    block.write_bytes(members)
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    command = [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
    command += [f"0:inout:{out}", f"1:uniform:{block}"]
    ran = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    values = struct.unpack("<6f", out.read_bytes())
    assert values == expected
