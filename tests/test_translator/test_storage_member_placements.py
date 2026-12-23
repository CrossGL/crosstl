"""Member placements (``@offset``, ``@align``) in the structs a storage buffer holds.

No generator reproduces them: each declares the element struct of a ``StructuredBuffer<S>``, a ``buffer S*`` and
the struct of a buffer block by the buffer's rules alone, so a placement that moves a scalar made the translated
program read other bytes than the host wrote. Every target but CrossGL refuses such a placement with
:class:`MemberPlacementError`; placements that agree with the buffer's rules are accepted.
"""

import pytest

import crosstl
from crosstl.translator.semantics.member_placements import MemberPlacementError

TARGETS = (
    "vulkan",
    "opengl",
    "directx",
    "metal",
    "slang",
    "cuda",
    "hip",
    "wgsl",
    "mojo",
    "rust",
)

HLSL = """
struct S {
    float a;
    %s
    float c;
};
StructuredBuffer<S> src : register(t0);
RWStructuredBuffer<float> dst : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst[0] = %s + src[0].c;
}
"""

CROSSGL = """
shader Probe {
    %s
    %s
    RWStructuredBuffer<float> dst;
    compute {
    @ numthreads(1, 1, 1)
    void main(uvec3 id @ gl_GlobalInvocationID) {
        dst[0] = %s;
    }
    }
}
"""


def _translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def _outcome(tmp_path, name, source, backend):
    try:
        _translate(tmp_path, name, source, backend)
    except MemberPlacementError as exc:
        assert exc.code == "project.translate.member-placement-unsupported"
        return "refused"
    return "ok"


@pytest.mark.parametrize("backend", TARGETS)
def test_structured_buffer_offset_that_moves_a_member_is_refused(tmp_path, backend):
    source = HLSL % ("[[vk::offset(16)]] float b;", "src[1].b")
    with pytest.raises(MemberPlacementError) as caught:
        _translate(tmp_path, "moved.hlsl", source, backend)
    message = str(caught.value)
    assert "storage buffer 'src'" in message
    assert "struct 'S'" in message
    assert "hlsl_structured" in message


def test_crossgl_output_keeps_a_structured_buffer_offset(tmp_path):
    source = HLSL % ("[[vk::offset(16)]] float b;", "src[1].b")
    assert "float b @offset(16);" in _translate(tmp_path, "moved.hlsl", source, "cgl")


@pytest.mark.parametrize("backend", TARGETS)
def test_structured_buffer_offset_at_the_rules_offset_is_accepted(tmp_path, backend):
    source = HLSL % ("[[vk::offset(4)]] float b;", "src[1].b")
    assert _outcome(tmp_path, "agrees.hlsl", source, backend) == "ok"


@pytest.mark.parametrize("backend", ("vulkan", "opengl", "directx", "metal"))
def test_vector_offset_in_a_buffer_stored_as_words_is_refused(tmp_path, backend):
    # The SPIR-V and GLSL targets store an HLSL structured buffer holding a vec3 as words, at offsets computed
    # without the placement.
    source = HLSL % ("[[vk::offset(16)]] float3 b;", "src[1].b.y")
    assert _outcome(tmp_path, "vector.hlsl", source, backend) == "refused"


@pytest.mark.parametrize("backend", ("vulkan", "opengl", "directx", "metal", "cuda"))
def test_glsl_buffer_block_member_offset_is_refused(tmp_path, backend):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Src { float a; layout(offset = 16) float b; float c; } src;
layout(std430, binding = 1) buffer Dst { float v[]; } dst;
void main() { dst.v[0] = src.b + src.c; }
"""
    assert _outcome(tmp_path, "block.comp", source, backend) == "refused"


@pytest.mark.parametrize(
    "structs, declaration, expression, expected",
    [
        # A placement inside a struct the element holds moves the scalars after it.
        (
            "struct Inner { float x; float y @offset(8); }\n"
            "    struct S { float a; Inner i; float c; }",
            "buffer S* src;",
            "src[1].i.y + src[0].c",
            "refused",
        ),
        # An alignment that moves no member of one element still changes the element stride.
        (
            "struct S { float a @align(16); }",
            "buffer S* src;",
            "src[1].a",
            "refused",
        ),
        # Offsets equal to the std430 ones, as an importer writes for every member, are accepted.
        (
            "struct S { vec4 a @offset(0); float s @offset(16); }",
            "buffer S* src;",
            "src[1].a.y + src[0].s",
            "ok",
        ),
        # A runtime-sized array after a placement starts where the placement puts it.
        (
            "struct S { float a; float b @offset(16); float v[]; }",
            "S src @glsl_buffer_block(std430);",
            "src.v[0]",
            "refused",
        ),
        (
            "struct S { float a; float b @offset(4); float v[]; }",
            "S src @glsl_buffer_block(std430);",
            "src.v[0] + src.b",
            "ok",
        ),
    ],
)
@pytest.mark.parametrize("backend", ("vulkan", "opengl", "metal", "cuda"))
def test_crossgl_storage_placements(
    tmp_path, backend, structs, declaration, expression, expected
):
    source = CROSSGL % (structs, declaration, expression)
    assert _outcome(tmp_path, "probe.cgl", source, backend) == expected
