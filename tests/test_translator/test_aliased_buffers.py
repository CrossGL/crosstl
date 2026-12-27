"""Storage buffers that the source binds at one descriptor set and binding are views of one memory."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.aliased_buffers import AliasedBuffersUnsupportedError
from tests.test_translator import test_memory_views as views

RUNS = ("vulkan", "opengl", "slang", "directx")
FLOATS = """#version 460
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer A { uint a[]; };
layout(std430, binding = 0) buffer B { vec4 b[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    a[i * 4 + 1] = floatBitsToUint(b[i].x + 1.0);
}
"""
EXTENSIONS = """#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
"""
NARROW = "#version 460\n" + EXTENSIONS + """layout(local_size_x = 4) in;
layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 0) readonly buffer B { uint16_t b[]; };
layout(std430, binding = 0) readonly buffer C { uint8_t c[]; };
layout(std430, binding = 1) writeonly buffer O { uint o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = a[i] + uint(b[i * 2 + 1]) + uint(c[i * 4 + 2]);
    o[4 + i] = uint(b.length());
}
"""
# How llama.cpp reads quantized blocks: as numbers and as packed halves of words.
BLOCKS = "#version 460\n" + EXTENSIONS + """layout(local_size_x = 4) in;
struct Bytes { float16_t d; uint8_t q[16]; };
struct Halves { uint16_t d; uint16_t q[8]; };
layout(std430, binding = 0) readonly buffer A { Bytes a[]; };
layout(std430, binding = 0) readonly buffer B { Halves b[]; };
layout(std430, binding = 1) writeonly buffer O { float o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = float(a[i].d) * float(uint(b[i].q[i & 7]) & 0xFu) + float(a[i].q[3]);
}
"""
THREE_COMPONENTS = """#version 460
layout(local_size_x = 4) in;
layout(std430, binding = 0) readonly buffer A { vec4 a[]; } A1;
layout(std430, binding = 0) readonly buffer B { vec3 b[]; } B1;
layout(std430, binding = 1) buffer O { uvec2 o[]; };
layout(std430, binding = 1) buffer P { vec3 p[]; };
float sum(uint i) { return B1.b[i].y + B1.b[i][i & 1]; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec3 v = B1.b[i + 1];
    o[i * 2] = uvec2(floatBitsToUint(A1.a[i].w), floatBitsToUint(sum(i)));
    if (i == 3) p[4 + i] = v;
    o[i * 2 + 1].y = uint(p.length());
}
"""
WIDE = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_atomic_int64 : require
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer A { uint a[]; };
layout(std430, binding = 0) buffer B { uint64_t b[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    atomicMax(b[2], (uint64_t(i) << 32) | 7ul);
    atomicAdd(a[0], a[1] + i);
}
"""
RAMP = [0x3F800000 + i * 0x10000 for i in range(32)]
PACKED = [(0x3C00 + i * 7) | (0x4200 + i * 3) << 16 for i in range(40)]
PROGRAMS = {
    "floats": (FLOATS, [RAMP[:16]]),
    "narrow": (NARROW, [PACKED, [0] * 8]),
    "blocks": (BLOCKS, [PACKED, [0] * 4]),
    "three-components": (THREE_COMPONENTS, [RAMP, [0] * 40]),
    "wide": (WIDE, [[0, 5, 0, 0, 1, 2], [0]]),
}


def _translate(tmp_path, source, target, suffix=".comp"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.fixture
def source_results(tmp_path, monkeypatch):
    """The words that the source itself, compiled by glslang, leaves in the buffers."""

    def run(source, buffers):
        with monkeypatch.context() as context:
            context.setattr(views, "_translate", lambda *_args, **_options: source)
            return views._results(tmp_path, "opengl", source, ".comp", buffers)

    return run


@pytest.mark.parametrize("target", RUNS)
@pytest.mark.parametrize("name", list(PROGRAMS))
def test_views_of_one_binding_give_the_values_of_the_source(
    tmp_path, source_results, name, target
):
    source, buffers = PROGRAMS[name]
    if name == "wide" and target in ("slang", "directx"):
        pytest.skip("atomics of two widths need two declarations")
    expected = source_results(source, buffers)

    assert views._results(tmp_path, target, source, ".comp", buffers) == expected


def test_spirv_declares_both_buffers_as_aliased(tmp_path):
    code = _translate(tmp_path, FLOATS, "vulkan")

    assert len(re.findall(r"OpDecorate %\w+ Binding 0\n", code)) == 2
    assert len(re.findall(r"OpDecorate %\w+ Aliased\n", code)) == 2


def test_hlsl_binds_one_register(tmp_path):
    code = _translate(tmp_path, FLOATS, "directx")

    assert "register(u0)" in code
    assert "register(u1)" not in code


@pytest.mark.parametrize("target", ["metal", "cuda", "hip"])
def test_c_languages_read_the_buffer_through_a_pointer(tmp_path, target):
    code = _translate(tmp_path, FLOATS, target)

    assert re.search(r"float4 ?\*", code), code


@pytest.mark.parametrize("target", ["wgsl", "opencl", "rust", "mojo"])
def test_other_targets_read_the_words_of_one_buffer(tmp_path, target):
    code = _translate(tmp_path, FLOATS, target)

    assert "b_2" not in code


def test_blocks_with_a_header_are_refused_where_one_buffer_is_bound(tmp_path):
    source = FLOATS.replace("vec4 b[];", "uint count; vec4 b[];")

    assert "b_2" in _translate(tmp_path, source, "opengl")
    with pytest.raises(AliasedBuffersUnsupportedError, match="binding 0"):
        _translate(tmp_path, source, "directx")


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_a_buffer_that_nothing_reads_is_left_out(tmp_path, target):
    source = FLOATS.replace("floatBitsToUint(b[i].x + 1.0)", "i")

    assert "b_2" not in _translate(tmp_path, source, target)


@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_spirv_modules_with_aliased_buffers(tmp_path, target):
    if not (shutil.which("glslangValidator") and shutil.which("spirv-dis")):
        pytest.skip("glslangValidator or spirv-dis is not installed")
    shader = tmp_path / "shader.comp"
    shader.write_text(FLOATS, encoding="utf-8")
    binary = tmp_path / "shader.spv"
    subprocess.run(
        ["glslangValidator", "-V", str(shader), "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    assembly = tmp_path / "shader.spvasm"
    subprocess.run(["spirv-dis", str(binary), "-o", str(assembly)], check=True)

    code = crosstl.translate(str(assembly), backend=target, format_output=False)

    assert "asfloat(" in code or "bitcast<f32>(" in code


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_vk_binding_attributes_of_hlsl(tmp_path, target):
    source = """[[vk::binding(1)]] RWStructuredBuffer<uint> a;
[[vk::binding(1)]] RWStructuredBuffer<float4> b;
[[vk::binding(0)]] RWStructuredBuffer<uint> outp;
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outp[id.x] = asuint(b[id.x].y) + a[id.x];
}
"""
    words = [i * 77 for i in range(16)]

    outp, _ = views._results(tmp_path, target, source, ".hlsl", [[0] * 4, words])

    assert outp == [words[4 * i + 1] + words[i] for i in range(4)]


@pytest.mark.parametrize(
    "other, possible",
    [(("third",), False), (("third", "second"), True), ((), True)],
)
def test_only_check_uses_when_two_buffers_can_belong_to_one_entry(other, possible):
    from crosstl.translator import ast as A
    from crosstl.translator.semantics.aliased_buffers import _may_share_entry

    a = A.VariableNode("a", A.PrimitiveType("float"))
    b = A.VariableNode("b", A.PrimitiveType("float"))
    a.add_annotation("shared_entry_argument", ("first", "second"))
    if len(other) == 1:
        b.add_annotation("entry_argument", other[0])
    elif other:
        b.add_annotation("shared_entry_argument", other)
    assert _may_share_entry([a, b]) is possible
    assert _may_share_entry([b, a]) is possible
