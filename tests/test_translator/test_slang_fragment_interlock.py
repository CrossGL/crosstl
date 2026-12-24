"""Slang output writes a GLSL fragment interlock critical section as rasterizer-ordered views.

GLSL's GL_ARB_fragment_shader_interlock orders the memory accesses between ``beginInvocationInterlockARB()`` and
``endInvocationInterlockARB()`` of the fragments that cover one pixel. Slang has no such calls; it orders the
accesses to a ``RasterizerOrdered*`` view, which slangc compiles for SPIR-V to an
``OpBeginInvocationInterlockEXT``/``OpEndInvocationInterlockEXT`` section around them. Slang output refused both calls;
it now marks every resource the section reaches ``@rasterizer_ordered`` (the pass Metal output uses for its raster
order groups) and drops the calls.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused

BUFFER_SECTION = """#version 460
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(std430, binding = 0) buffer Accum {
    vec4 accum[];
};
layout(std430, binding = 1) buffer Log {
    uint hits[];
};
void main() {
    uint k = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x);
    hits[k] = 1u;
    beginInvocationInterlockARB();
    accum[k] = accum[k] + vec4(uv, 0.0, 1.0);
    endInvocationInterlockARB();
    color = vec4(uv, 0.0, 1.0);
}
"""

IMAGE_SECTION = """#version 460
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(rgba32f, binding = 0) uniform image2D accum;
void blend(ivec2 p) {
    imageStore(accum, p, imageLoad(accum, p) + vec4(uv, 0.0, 1.0));
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    beginInvocationInterlockARB();
    blend(p);
    endInvocationInterlockARB();
    color = vec4(uv, 0.0, 1.0);
}
"""

COMPUTE_CALL = """
shader Interlock {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() {
            beginInvocationInterlockARB();
            outp[0] = 1.0;
            endInvocationInterlockARB();
        }
    }
}
"""


def translate(tmp_path, source, name, backend="slang"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def slangc_spirv(tmp_path, output):
    """The SPIR-V disassembly slangc writes for ``output``, or ``None`` without slangc and spirv-dis."""
    if not (shutil.which("slangc") and shutil.which("spirv-dis")):
        return None
    source = tmp_path / "out.slang"
    source.write_text(output, encoding="utf-8")
    module = tmp_path / "out.spv"
    compiled = subprocess.run(
        ["slangc", str(source), "-target", "spirv", "-o", str(module)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr + output
    return subprocess.run(
        ["spirv-dis", str(module)], capture_output=True, text=True, check=True
    ).stdout


def test_a_buffer_block_in_the_section_becomes_a_rasterizer_ordered_view(tmp_path):
    output = translate(tmp_path, BUFFER_SECTION, "buffer.frag")

    assert "InvocationInterlock" not in output
    accum = re.search(r"(\w+) accum\w*\s*:\s*register\(u0\)", output)
    hits = re.search(r"(\w+) \w+\s*:\s*register\(u1\)", output)
    assert accum is not None and hits is not None, output
    assert accum.group(1) == "RasterizerOrderedByteAddressBuffer"
    # The log buffer is written outside the section, so its accesses stay unordered.
    assert hits.group(1) == "RWByteAddressBuffer"

    disassembly = slangc_spirv(tmp_path, output)
    if disassembly is not None:
        assert "OpExecutionMode %main PixelInterlockOrderedEXT" in disassembly
        assert "OpBeginInvocationInterlockEXT" in disassembly
        assert "OpEndInvocationInterlockEXT" in disassembly


def test_an_image_a_helper_reaches_from_the_section_is_ordered(tmp_path):
    output = translate(tmp_path, IMAGE_SECTION, "image.frag")

    assert "InvocationInterlock" not in output
    assert re.search(r"RasterizerOrderedTexture2D<float4> accum\b", output), output
    # slangc converts no RasterizerOrderedTexture2D argument to a RWTexture2D parameter, so the helper takes the
    # ordered view.
    assert "RWTexture2D" not in output

    disassembly = slangc_spirv(tmp_path, output)
    if disassembly is not None:
        assert "OpBeginInvocationInterlockEXT" in disassembly


@pytest.mark.parametrize(
    ("backend", "refusal"),
    [("slang", SlangLoweringRefused), ("metal", MetalLoweringRefused)],
)
def test_interlock_calls_outside_a_fragment_stage_stay_refused(
    tmp_path, backend, refusal
):
    # The shared pass lowers fragment entries only; it used to drop a compute stage's calls as well.
    with pytest.raises(refusal, match="beginInvocationInterlockARB"):
        translate(tmp_path, COMPUTE_CALL, "compute.cgl", backend)
