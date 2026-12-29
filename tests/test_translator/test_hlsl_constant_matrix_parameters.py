"""Metal ``constant floatCxR &m [[buffer(n)]]`` entry parameters become HLSL constant buffers.

Scalars and vectors passed this way already became constant buffers, but matrices did not: a vertex function's
``constant float4x4 &transform`` became a per-vertex input (``float4x4 transform : TEXCOORD0``), and a kernel's became
an entry parameter without a semantic. ``test_single_constants.py`` reads the ones whose columns MSL packs closer.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

VERTEX = """
#include <metal_stdlib>
using namespace metal;
struct VertexIn { float3 position [[attribute(0)]]; };
struct VertexOut { float4 position [[position]]; };
vertex VertexOut shade(VertexIn in [[stage_in]],
                       constant float4x4 &transform [[buffer(1)]],
                       constant float3x3 &normals [[buffer(2)]],
                       constant float4x3 &skew [[buffer(3)]]) {
    VertexOut out;
    float3 bent = normals * in.position + skew * float4(in.position, 1.0);
    out.position = transform * float4(bent, 1.0);
    return out;
}
"""

KERNEL = """
#include <metal_stdlib>
using namespace metal;
kernel void apply(constant float4x4 &m [[buffer(0)]],
                  device float4 *values [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    values[tid] = m * values[tid];
}
"""


def _translate(tmp_path, source, **options):
    path = tmp_path / "shader.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend="directx", source_options=options or None
    )


def _compile(tmp_path, hlsl, profile, entry):
    dxc = shutil.which("dxc")
    if dxc is None:
        return None
    path, listing = tmp_path / "shader.hlsl", tmp_path / "shader.asm"
    path.write_text(hlsl, encoding="utf-8")
    completed = subprocess.run(
        [dxc, "-T", profile, "-E", entry, str(path), "-Fc", str(listing)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-2000:]
    return listing.read_text(encoding="utf-8", errors="replace")


def test_vertex_matrix_constants_become_constant_buffers(tmp_path):
    hlsl = _translate(tmp_path, VERTEX)
    entry = re.search(r"VertexOut VSMain\(([^)]*)\)", hlsl)
    assert entry and entry.group(1).strip() == "VertexIn in_", hlsl
    for name, kind, slot in (
        ("transform", "float4x4", "b1"),
        ("normals", "float3x3", "b2"),
        ("skew", "float3x4", "b3"),
    ):
        assert re.search(
            rf"cbuffer shade_{name}_Constants : register\({slot}\)\s*\{{\s*{kind} shade_{name};",
            hlsl,
        ), name
    assert "TEXCOORD" not in hlsl.split("VSMain", 1)[1].split(")", 1)[0]
    listing = _compile(tmp_path, hlsl, "vs_6_0", "VSMain")
    if listing is not None:
        # Every column starts a 16-byte register, as in MSL for 3- and 4-row float columns.
        assert re.search(
            r"column_major float3x3 shade_normals;\s*; Offset:\s+0", listing
        )


def test_kernel_matrix_constant_becomes_a_constant_buffer(tmp_path):
    hlsl = _translate(tmp_path, KERNEL, threadgroup_size=(64, 1, 1))
    assert re.search(r"cbuffer apply_m_Constants : register\(b0\)", hlsl)
    # The formatter may wrap the entry signature.
    assert re.search(
        r"void CSMain\(\s*uint3 \w+\s*:\s*SV_DispatchThreadID\)", hlsl
    ), hlsl
    _compile(tmp_path, hlsl, "cs_6_0", "CSMain")


@pytest.mark.parametrize("target", ["directx", "vulkan", "opengl", "slang"])
def test_crossgl_matrix_constants_have_their_columns_16_bytes_apart(tmp_path, target):
    """A CrossGL constant without a declared layout follows std140, as HLSL's registers do."""
    source = """
    shader Kernel {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main(constant mat2& m @buffer(0), RWStructuredBuffer<float> o @buffer(1)) {
                o[0] = m[0][1] + o[1];
                o[1] = m[1][0];
            }
        }
    }
    """
    columns = [1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    buffers = [("f", columns), ("f", [0.0, 5.0])]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cgl")
    assert list(result[1]) == [7.0, 3.0]
