"""Packed Metal structures and compiler hint attributes."""

import pytest

import crosstl
from crosstl.backend.Metal.struct_packing import MetalPackedStructError


def translate(source, tmp_path, target="metal"):
    path = tmp_path / "shader.metal"
    path.write_text(f"#include <metal_stdlib>\nusing namespace metal;\n{source}\n")
    return crosstl.translate(str(path), backend=target, format_output=False)


def kernel(struct, body="output[1].weight = 1.0f;"):
    return f"{struct}\nkernel void run(device S* output [[buffer(0)]]) {{ {body} }}"


MEMBERS = "float weight; float2 position; float4 color[2];"
PACKED_SPELLINGS = [
    f"struct __attribute__((packed)) S {{ {MEMBERS} }};",
    f"struct __attribute__((__packed__)) S {{ {MEMBERS} }};",
    f"struct [[gnu::packed]] S {{ {MEMBERS} }};",
    f"struct S {{ {MEMBERS} }} __attribute__((packed));",
    f"typedef struct __attribute__((packed)) {{ {MEMBERS} }} S;",
    f"typedef struct {{ {MEMBERS} }} __attribute__((packed)) S;",
    f"#pragma pack(push, 4)\nstruct S {{ {MEMBERS} }};\n#pragma pack(pop)",
    f"#pragma pack(1)\nstruct S {{ {MEMBERS} }};\n#pragma pack()",
]


@pytest.mark.parametrize("struct", PACKED_SPELLINGS)
def test_vectors_of_a_packed_structure_lose_their_alignment(struct, tmp_path):
    generated = translate(kernel(struct), tmp_path)

    assert "packed_float2 position;" in generated
    assert "packed_float4 color[2];" in generated


@pytest.mark.parametrize("struct", PACKED_SPELLINGS)
def test_size_of_a_packed_structure(struct, tmp_path):
    generated = translate(kernel(struct, "output[0].weight = sizeof(S);"), tmp_path)

    assert ".weight = 44;" in generated


def test_pragma_pack_ends_where_it_is_popped(tmp_path):
    source = (
        "#pragma pack(push, 1)\nstruct S { float weight; float2 position; };\n"
        "#pragma pack(pop)\nstruct T { float weight; float2 offset; };\n"
        "kernel void run(device S* output [[buffer(0)]], device T* input [[buffer(1)]])"
        " { output[0].position = input[0].offset; }"
    )
    generated = translate(source, tmp_path)

    assert "packed_float2 position;" in generated
    assert " packed_float2 offset;" not in generated
    assert "#pragma pack" not in generated


def test_a_structure_that_packing_does_not_change(tmp_path):
    struct = (
        "struct __attribute__((packed)) S { float2 position; float weight; float w; };"
    )
    generated = translate(kernel(struct), tmp_path)

    assert " float2 position;" in generated


def test_a_packed_member(tmp_path):
    struct = "struct S { float weight; float2 position __attribute__((packed)); };"

    assert "packed_float2 position;" in translate(kernel(struct), tmp_path)


@pytest.mark.parametrize(
    "members",
    [
        "char tag; float weight;",
        # A packed structure keeps the 16 bytes of a float3.
        "float weight; float3 position;",
        "float weight; float4x4 transform;",
    ],
)
@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
def test_layouts_without_a_crossgl_type_are_refused(members, target, tmp_path):
    struct = f"struct __attribute__((packed)) S {{ {members} }};"

    with pytest.raises(MetalPackedStructError):
        translate(kernel(struct), tmp_path, target)


def test_an_unused_packed_structure_is_not_refused(tmp_path):
    source = (
        "struct __attribute__((packed)) Header { char tag; uint length; };\n"
        + kernel("struct S { float weight; };")
    )

    assert "output[1].weight = 1.0;" in translate(source, tmp_path)


@pytest.mark.parametrize(
    "helper",
    [
        "__attribute__((always_inline)) static float twice(float x) { return x * 2; }",
        "static inline __attribute__((always_inline, flatten)) float twice(float x) { return x * 2; }",
        "[[gnu::noinline]] float twice(float x) { return x * 2; }",
        "[[nodiscard]] inline float twice(float x) { return x * 2; }",
        "float twice(float x, __attribute__((unused)) int y = 0) { return x * 2; }",
        "float twice(float x, [[maybe_unused]] int y = 0) { return x * 2; }",
        "template <typename T> __attribute__((__always_inline__)) T twice(T x) { return x * 2; }",
    ],
)
@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
def test_compiler_hints_do_not_reach_the_output(helper, target, tmp_path):
    source = f"{helper}\n" + kernel(
        "struct S { float weight; };", "output[0].weight = twice(output[1].weight);"
    )
    generated = translate(source, tmp_path, target)

    for hint in ("always_inline", "flatten", "noinline", "nodiscard", "@"):
        assert hint not in generated


def test_packing_applies_in_units_with_templates(tmp_path):
    # A unit with templates is expanded on its own path before its functions are instantiated.
    path = tmp_path / "packed.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
template <typename T> T twice(T value) { return value * 2; }
#pragma pack(push, 1)
struct Packed { float a; float2 b; float c; };
#pragma pack(pop)
kernel void k(device Packed* p [[buffer(0)]]) { p[1].a = twice(p[0].c); }
""")
    output = crosstl.translate(str(path), "opengl", format_output=False)
    # Four words per element; the aligned structure has six.
    assert "p[((uint(0) * 4u) + 3u)]" in output
