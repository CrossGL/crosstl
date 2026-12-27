"""8-bit members of a Metal constant structure in HLSL, and the type of a sample mask in GLSL."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Part { char a; uchar b; };
struct Settings {
    float3x3 n; float dt; bool on; char pad; short s; uchar4 c; char k[3]; Part parts[2]; packed_uchar3 q;
};
kernel void run(constant Settings& u [[buffer(1)]], device int* o [[buffer(0)]],
                uint i [[thread_position_in_grid]]) {
    o[i] = u.pad + u.s + u.c.w + u.k[i % 3] + u.parts[1].b + u.parts[0].a + u.q.z;
}
"""


def test_hlsl_reads_bytes_of_constant_registers(tmp_path):
    path = tmp_path / "bytes.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    registers = "__crossgl_u_block_registers"
    # The offsets of the Metal structure: pad 53, s 54, c 56, k 60, parts 63, q 67.
    for read in (
        f"u.pad = (int({registers}[3].y << 16) >> 24);",
        f"u.s = asint16(uint16_t({registers}[3].y >> 16));",
        f"(({registers}[3].z >> 24) & 0xffu)",
        f"u.k[1] = (int({registers}[3].w << 16) >> 24);",
        f"u.parts[0].a = (int({registers}[3].w) >> 24);",
        f"u.parts[1].b = (({registers}[4].x >> 16) & 0xffu);",
        f"(({registers}[4].y >> 8) & 0xffu)",
    ):
        assert read in code, code
    if shutil.which("dxc") is None:
        pytest.skip("DXC is not installed")
    output = tmp_path / "bytes.hlsl"
    output.write_text(code)
    command = "dxc -T cs_6_2 -enable-16bit-types -E CSMain".split()
    result = subprocess.run([*command, str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_glsl_writes_the_sample_mask_as_an_integer(tmp_path):
    path = tmp_path / "mask.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
struct Out { float4 color [[color(0)]]; uint cover [[sample_mask]]; };
fragment Out shade(float4 p [[position]], uint s [[sample_id]]) {
    Out o; o.color = p; o.cover = 1 << s; return o;
}
""")
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "gl_SampleMask[0] = int(" in code
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslang is not installed")
    output = tmp_path / "mask.frag"
    output.write_text(code)
    result = subprocess.run(
        ["glslangValidator", str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout
