"""HLSL output writes a fragment interlock critical section as rasterizer-ordered views.

GL_ARB_fragment_shader_interlock (and SPV_EXT_fragment_shader_interlock, which CrossTL imports as the same two calls)
orders the accesses between ``beginInvocationInterlockARB()`` and ``endInvocationInterlockARB()`` of the fragments
that cover one pixel. HLSL has no critical section; a ``RasterizerOrdered*`` view orders every access overlapping
fragments make to it in primitive order (Shader Model 5.1, rasterizer ordered views). HLSL output marks each resource
the section reaches as rasterizer ordered, as Metal output does with ``raster_order_group``, and drops the calls;
before, it wrote the GLSL calls and refused them.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_refusals import DirectXLoweringRefused

BLOCK = """#version 460
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(std430, binding = 0) buffer Accum {
    vec4 accum[];
};
void main() {
    uint k = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x);
    beginInvocationInterlockARB();
    accum[k] = accum[k] + vec4(uv, 0.0, 1.0);
    endInvocationInterlockARB();
    color = vec4(uv, 0.0, 1.0);
}
"""

IMAGE = """#version 460
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(rgba32f, binding = 0) uniform image2D accum;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    beginInvocationInterlockARB();
    imageStore(accum, p, imageLoad(accum, p) + vec4(uv, 0.0, 1.0));
    endInvocationInterlockARB();
    color = vec4(uv, 0.0, 1.0);
}
"""

# A struct element loads through a helper, which takes the rasterizer-ordered view; a block read only after the
# section stays an ordinary view.
STRUCT = """#version 460
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
struct Cell { vec4 sum; uint count; };
layout(std430, binding = 0) buffer Cells { Cell cells[]; };
layout(std430, binding = 1) buffer Other { vec4 other[]; };
layout(location = 0) out vec4 color;
void main() {
    uint k = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x);
    beginInvocationInterlockARB();
    Cell c = cells[k];
    c.sum += vec4(1.0);
    c.count += 1u;
    cells[k] = c;
    endInvocationInterlockARB();
    color = c.sum + other[k];
}
"""

COMPUTE = """
shader main {
    compute {
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp, uvec3 id @gl_GlobalInvocationID) {
            beginInvocationInterlockARB();
            outp[id.x] = 1.0;
            endInvocationInterlockARB();
        }
    }
}
"""


def _translate(tmp_path, source, suffix=".frag"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_block_in_the_section_is_a_rasterizer_ordered_view(tmp_path):
    code = _translate(tmp_path, BLOCK)
    assert "RasterizerOrderedByteAddressBuffer accum" in code
    assert "RWByteAddressBuffer" not in code
    assert "InvocationInterlock" not in code


def test_image_in_the_section_is_a_rasterizer_ordered_texture(tmp_path):
    code = _translate(tmp_path, IMAGE)
    assert "RasterizerOrderedTexture2D<float4> accum" in code
    assert "RWTexture2D" not in code
    assert "InvocationInterlock" not in code


def test_struct_loads_take_the_rasterizer_ordered_view(tmp_path):
    code = _translate(tmp_path, STRUCT)
    assert "RasterizerOrderedByteAddressBuffer cells" in code
    assert "RWByteAddressBuffer other" in code
    assert "__crossgl_load_rov_glsl_buffer_Cell" in code
    assert "(RasterizerOrderedByteAddressBuffer buffer, uint offset)" in code
    assert "InvocationInterlock" not in code


def test_interlock_outside_a_fragment_stage_is_refused(tmp_path):
    with pytest.raises(DirectXLoweringRefused, match="beginInvocationInterlockARB"):
        _translate(tmp_path, COMPUTE, ".cgl")


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("source", [BLOCK, IMAGE, STRUCT])
@pytest.mark.parametrize("spirv", [False, True])
def test_dxc_compiles_the_rasterizer_ordered_views(tmp_path, source, spirv):
    shader = tmp_path / "shader.hlsl"
    shader.write_text(_translate(tmp_path, source), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "ps_6_6", "-E", "PSMain", str(shader)]
    command += ["-spirv", "-fspv-target-env=vulkan1.2"] if spirv else []
    command += ["-Fo", str(tmp_path / "shader.out")]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
