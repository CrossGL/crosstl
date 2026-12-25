"""Members of one and two bytes in a Metal ``constant`` struct, in SPIR-V, WGSL and Slang output."""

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


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "slang"))
def test_narrow_members_are_read_from_their_bytes(tmp_path, target):
    source = tmp_path / "in.metal"
    source.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(source), target, format_output=False)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(target)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(target, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    subprocess.run(["spirv-as", str(text), "-o", str(binary)], check=True)
    out, block = tmp_path / "out.bin", tmp_path / "block.bin"
    out.write_bytes(bytes(24))
    # Metal: n 0, r2 4, r3 6, flag 8, k 9, f 12, h 24, last 26, v 32.
    members = struct.pack("<ihhBBxx", 1, -3, 200, 1, 250) + struct.pack(
        "<3f", 0.5, 1.5, 2.5
    )
    members += struct.pack("<e?x4x", -0.25, True) + struct.pack("<3f4x", 7, 8, 9)
    block.write_bytes(members)
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    command = [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
    command += [f"0:inout:{out}", f"1:uniform:{block}"]
    ran = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    values = struct.unpack("<6f", out.read_bytes())
    assert values == (-600.0, 251.5, -0.25, 1.0, 17.0, 2.5)
