"""Uniform blocks with 64-bit integer members keep the offsets of the source (#5483).

A Metal ``constant`` struct reaches the generators as a block that declares Metal's layout. Its ``long`` and ``ulong``
members are eight bytes aligned to eight, and their vectors are aligned to their size.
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
from tools.coverage import execution, lowering, runner

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Args {
    int count;
    ulong stride;
    packed_float3 origin;
    ulong2 extent;
    long3 start;
    int step;
    long back[2];
    float scale;
};
kernel void k(constant Args& args [[buffer(0)]], device uint* dst [[buffer(1)]]) {
    dst[0] = uint(args.count);
    dst[1] = uint(args.stride >> 32);
    dst[2] = uint(args.stride);
    dst[3] = as_type<uint>(args.origin.z);
    dst[4] = uint(args.extent.y);
    dst[5] = uint(args.start.z >> 32);
    dst[6] = uint(args.step);
    dst[7] = uint(args.back[1]);
    dst[8] = as_type<uint>(args.scale);
}
"""
# Offsets by the Metal Shading Language specification, section 2.2 and 2.5: long3 has the size and alignment of long4.
OFFSETS = [0, 8, 16, 32, 64, 96, 104, 120]
FORMATS = ["<i", "<Q", "<3f", "<2Q", "<3q", "<i", "<2q", "<f"]
VALUES = [
    (7,),
    (0x1122334455667788,),
    (1.0, 2.0, 3.5),
    (5, 6),
    (8, 9, 10 << 32),
    (11,),
    (12, 13),
    (0.25,),
]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


EXPECTED = [7, 0x11223344, 0x55667788, _bits(3.5), 6, 10, 11, 13, _bits(0.25)]


def _translate(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_spirv_places_wide_integers_where_metal_does(tmp_path):
    code = _translate(tmp_path, "vulkan")
    offsets = {}
    for name, index, offset in re.findall(
        r"OpMemberDecorate (%\S+) (\d+) Offset (\d+)", code
    ):
        offsets.setdefault(name, {})[int(index)] = int(offset)
    assert [list(members.values()) for members in offsets.values()].count(OFFSETS) == 1


@pytest.mark.parametrize("target", ("spirv", "hlsl", "glsl"))
def test_wide_integers_are_read_from_their_bytes(tmp_path, target):
    code = _translate(tmp_path, runner.OUTPUT_BACKENDS[target])
    if not shutil.which("spirv-as") or not (
        target == "spirv" or lowering.can_lower(target)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    runtime = provision("vulkan-lavapipe")
    env = dict(runtime.env or {})
    if not (
        runtime.available
        and runtime.mode == "host"
        and env.get("CROSSTL_CONFORMANCE_VKRUN")
    ):
        pytest.skip("no host lavapipe with vkrun")
    assembly = code if target == "spirv" else execution.as_spirv(target, code)
    assert assembly, code
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly, encoding="utf-8")
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    data = bytearray(128)
    for offset, layout, value in zip(OFFSETS, FORMATS, VALUES):
        struct.pack_into(layout, data, offset, *value)
    block, results = tmp_path / "block.bin", tmp_path / "results.bin"
    block.write_bytes(data)
    results.write_bytes(bytes(4 * len(EXPECTED)))
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            *("1", "1", "1"),
            f"0:uniform:{block}",
            f"1:inout:{results}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    found = struct.unpack(f"<{len(EXPECTED)}I", results.read_bytes())
    assert list(found) == EXPECTED
