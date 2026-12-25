"""``DescriptorHandle<T>`` is stored as a ``uint2`` and read through the descriptor heaps, as slangc does."""

import re

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.backend.slang.slang_descriptor_handles import handle_type

SOURCE = """
struct Material {
    DescriptorHandle<Texture2D<float4>> tex; Texture2D.Handle more[2]; SamplerState.Handle samp; float k;
}
struct Tint { float4 tint; }
StructuredBuffer<Material> materials;
uniform StructuredBuffer<float4>.Handle buffer;
uniform DescriptorHandle<ConstantBuffer<Tint>> block;
RWStructuredBuffer<float4> o;
float4 fetch(Texture2D<float4> t) { return t.Load(int3(0)); }
Texture2D<float4>.Handle choose(Material m, bool b) { return b ? m.tex : m.more[1]; }
[shader("compute")] [numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {
    Material m = materials[t.x];
    o[0] = m.tex.SampleLevel(m.samp, float2(0, 0), 0) * m.k + (*buffer)[1] + buffer[2];
    o[1] = nonuniform(m.more[t.y]).SampleLevel(nonuniform(materials[t.y].samp), float2(0, 0), 0) + block.tint;
    o[2] = fetch(m.tex) + choose(m, t.x > 1).Load(int3(1));
    Texture2D<float4> held = m.tex;
    Texture2D.Handle stored = ResourceDescriptorHeap[t.x];
    RWTexture2D<float4> image = DescriptorHandle<RWTexture2D<float4>>(uint2(3, 0));
    image[t.xy] = held[uint2(1, 1)] + stored->Load(int3(2, 0, 0));
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "handles.slang"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_handles_are_indices_into_the_heaps(tmp_path):
    code = _translate(tmp_path, SOURCE, "cgl")
    for written in (
        "uvec2 more[2];",
        "texture2D(ResourceDescriptorHeap[m.tex.x])",
        "sampler(SamplerDescriptorHeap[NonUniformResourceIndex(materials[t.y].samp.x)])",
        "StructuredBuffer<float4>(ResourceDescriptorHeap[buffer_.x])[2]",
        "ConstantBuffer<Tint>(ResourceDescriptorHeap[block.x]).tint",
        "uvec2 stored = uvec2(t.x, 0);",
    ):
        assert written in code
    assert "DescriptorHandle" not in code


def test_the_heaps_take_slangc_bindings(tmp_path):
    code = _translate(tmp_path, SOURCE, "vulkan")
    names = dict(re.findall(r'OpName %(\w+) "(\w+)"', code))
    slots = {}
    for value, kind, number in re.findall(
        r"OpDecorate %(\w+) (DescriptorSet|Binding) (\d+)", code
    ):
        slots.setdefault(names[value].split("_")[0], set()).add((kind, int(number)))
    assert slots["ResourceDescriptorHeap"] == {("DescriptorSet", 1), ("Binding", 2)}
    assert slots["SamplerDescriptorHeap"] == {("DescriptorSet", 1), ("Binding", 0)}


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_hlsl_and_slang_read_their_own_heaps(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    assert "ResourceDescriptorHeap[NonUniformResourceIndex(index)]" in code


def test_a_handle_of_a_combined_texture_needs_vulkan(tmp_path):
    source = """RWStructuredBuffer<float4> o; [numthreads(1, 1, 1)] [shader("compute")]
    void main(DescriptorHandle<Sampler2D> both) { o[0] = both.SampleLevel(float2(0, 0), 0); }"""
    assert "OpTypeSampledImage" in _translate(tmp_path, source, "vulkan")
    with pytest.raises(SlangImportRefused, match="combined with its sampler"):
        _translate(tmp_path, source, "directx")


def test_the_short_name_of_a_handle_type():
    assert handle_type("Texture2D.Handle") == "DescriptorHandle<Texture2D>"
    assert (
        handle_type("StructuredBuffer<Texture2D<float4>.Handle>")
        == "StructuredBuffer<DescriptorHandle<Texture2D<float4>>>"
    )


def test_a_uniform_named_like_a_crossgl_keyword(tmp_path):
    source = """uniform float4 buffer; RWStructuredBuffer<float4> o;
    [numthreads(1, 1, 1)] [shader("compute")] void main() { o[0] = buffer; }"""
    assert "o[0] = buffer_;" in _translate(tmp_path, source, "cgl")


def test_the_query_for_native_handles_is_false(tmp_path):
    source = """RWStructuredBuffer<uint> o; [numthreads(1, 1, 1)] [shader("compute")]
    void main() { o[0] = usesNativeSpirvDescriptorHandle<Texture2D>() ? 1 : 2; }"""
    assert "o[0] = false ? 1 : 2;" in _translate(tmp_path, source, "cgl")
