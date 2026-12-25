"""Buffer references (GL_EXT_buffer_reference) stay references in GLSL output and are refused by targets without device addresses."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.buffer_references import (
    BufferReferenceUnsupportedError,
)

COMPUTE = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 1) in;
layout(buffer_reference) buffer Node;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Node { vec4 v; Node next; };
layout(buffer_reference, std430) readonly buffer Floats { float d[]; };
layout(push_constant) uniform P { Node head; Floats f; uint64_t address; } p;
layout(binding = 0) buffer O { vec4 o[]; };
void main() {
    Node n = p.head;
    for (int i = 0; i < 4; i++) { o[i] = n.v * p.f.d[i]; n = n.next; }
    p.head.v = vec4(2.0);
    Floats g = Floats(p.address);
    if (uint64_t(g) != 0) o[4].x = g.d[0];
}
"""
VERTEX = """#version 450
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer V { vec3 p; float w; };
struct S { V v; int k; };
layout(push_constant) uniform P { S s; uvec2 raw; } pc;
vec3 at(V v, int i) { V e = v + i; return e.p * V(v)[i].w; }
void main() {
    V r = V(pc.raw);
    if (uvec2(r) == uvec2(0)) r = pc.s.v;
    gl_Position = vec4(at(r, gl_VertexIndex) + pc.s.v[gl_InstanceIndex].p, 1.0);
}
"""
UNUSED = """#version 450
#extension GL_EXT_buffer_reference : require
layout(local_size_x = 1) in;
layout(buffer_reference) buffer Node { float d[]; };
layout(binding = 0) buffer O { float o[]; };
void main() { o[0] = 1.0; }
"""


def _translate(tmp_path, text, suffix, target):
    path = tmp_path / f"program.{suffix}"
    path.write_text(text, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check_vulkan(tmp_path, code, suffix):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / f"output.{suffix}"
    path.write_text(code, encoding="utf-8")
    command = ["glslangValidator", "--target-env", "vulkan1.3", "-V", "-o"]
    result = subprocess.run(
        [*command, str(tmp_path / "output.spv"), str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("through_crossgl", [False, True])
@pytest.mark.parametrize("text, suffix", [(COMPUTE, "comp"), (VERTEX, "vert")])
def test_glsl_output_keeps_buffer_references(tmp_path, text, suffix, through_crossgl):
    if through_crossgl:
        text = _translate(tmp_path, text, suffix, "cgl")
        code = _translate(tmp_path, text, "cgl", "opengl")
    else:
        code = _translate(tmp_path, text, suffix, "opengl")
    assert not re.search(r"\bstruct (Node|Floats|V)\b", code)
    if suffix == "comp":
        assert (
            "layout(buffer_reference, std430, buffer_reference_align = 16) buffer Node {"
            in code
        )
        assert "layout(buffer_reference, std430) readonly buffer Floats {" in code
        assert "Floats g = Floats(address);" in code
    else:
        assert "gl_VertexIndex" in code and "gl_InstanceID" not in code
    _check_vulkan(tmp_path, code, suffix)


@pytest.mark.parametrize(
    "target",
    ["metal", "directx", "wgsl", "gles", "cuda", "hip", "rust"],
)
def test_other_targets_refuse_buffer_references(tmp_path, target):
    with pytest.raises(BufferReferenceUnsupportedError) as refused:
        _translate(tmp_path, VERTEX, "vert", target)
    assert refused.value.project_diagnostic_code == (
        f"project.translate.{target}-buffer-reference-unsupported"
    )


@pytest.mark.parametrize("target", ["metal", "directx", "wgsl", "opengl"])
def test_unused_buffer_reference_blocks_are_accepted(tmp_path, target):
    assert _translate(tmp_path, UNUSED, "comp", target)
