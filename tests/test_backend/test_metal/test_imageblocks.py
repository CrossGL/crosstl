"""Metal imageblocks, pixel data types and raster order groups survive a round trip and are refused elsewhere."""

import re

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics.imageblocks import ImageblockUnsupportedError

OTHER_TARGETS = ("directx", "opengl", "vulkan", "wgsl", "slang", "cuda")

IMPLICIT = """
#include <metal_stdlib>
using namespace metal;

struct Pixel { half4 color [[color(0)]]; float depth [[color(1)]]; };

kernel void resolve(imageblock<Pixel, imageblock_layout_implicit> tile,
                    ushort2 at [[thread_position_in_threadgroup]]) {
    const ushort count = tile.get_num_colors(at);
    half4 sum = half4(0.0h);
    for (ushort i = 0; i < count; ++i) {
        const ushort mask = tile.get_color_coverage_mask(at, i);
        sum += tile.read(at, i, imageblock_data_rate::color).color * popcount(mask);
    }
    sum /= tile.get_num_samples();
    Pixel stored = tile.read(at + ushort2(0, 0));
    stored.color = sum;
    tile.write(stored, at, 0xF);
}
"""

EXPLICIT = """
#include <metal_stdlib>
using namespace metal;

struct Layers {
    rgba8unorm<half4> colors [[raster_order_group(0)]] [4];
    half depths [[raster_order_group(1)]] [4];
    rgb10a2<half4> last;
};
struct Stored { Layers values [[imageblock_data]]; };

kernel void clear(imageblock<Layers, imageblock_layout_explicit> tile,
                  ushort2 at [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock Layers* layers = tile.data(at);
    for (short i = 0; i < 4; ++i) {
        layers->colors[i] = half4(0.0h);
        layers->depths[i] = 1.0h;
    }
}

fragment Stored insert(float4 position [[position]], Layers layers [[imageblock_data]]) {
    Stored out;
    layers.colors[1] = half4(position);
    layers.depths[2] = layers.depths[1];
    out.values = layers;
    return out;
}

fragment half4 blend(Layers layers [[imageblock_data]],
                     half4 color [[color(0), raster_order_group(0)]]) {
    return color * half4(layers.colors[0]);
}
"""

PROGRAMMABLE_BLENDING = """
#include <metal_stdlib>
using namespace metal;

struct GBuffer {
    half4 albedo [[color(0), raster_order_group(1)]];
    float depth [[color(1), raster_order_group(0)]];
};

fragment GBuffer accumulate(GBuffer stored) {
    stored.albedo *= half(stored.depth);
    return stored;
}
"""

BUFFER_FORMAT = """
#include <metal_stdlib>
using namespace metal;

struct Texel { rgba8unorm<half4> color; float weight; };

kernel void fill(device Texel* texels [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    texels[i].color = half4(texels[i].weight);
}
"""


def translate(tmp_path, source, target, suffix="metal"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    return re.sub(
        r"\s+", " ", crosstl.translate(str(path), target, format_output=False)
    )


def test_implicit_imageblock_members_are_called(tmp_path):
    output = translate(tmp_path, IMPLICIT, "metal")
    assert "imageblock<Pixel, imageblock_layout_implicit> tile" in output
    assert "tile.get_num_colors(ushort2(at))" in output
    assert "popcount(" in output
    assert "tile.read(ushort2(at), i, imageblock_data_rate::color).color" in output
    assert "tile.get_num_samples()" in output
    assert re.search(r"tile\.write\(stored, ushort2\(at\), 15\)", output)


def test_explicit_imageblock_layout_is_kept(tmp_path):
    output = translate(tmp_path, EXPLICIT, "metal")
    assert "rgba8unorm<half4> colors [[raster_order_group(0)]][4];" in output
    assert "half depths [[raster_order_group(1)]][4];" in output
    assert "rgb10a2<half4> last;" in output
    assert "Layers values [[imageblock_data]];" in output
    assert "threadgroup_imageblock Layers* layers = tile.data(ushort2(at));" in output
    assert "Layers layers [[imageblock_data]]" in output
    assert "layers.depths[2] = layers.depths[1];" in output
    assert "half4 color [[color(0)]] [[raster_order_group(0)]]" in output
    assert "user(" not in output


def test_crossgl_text_translates_as_the_metal_source_does(tmp_path):
    for source in (IMPLICIT, EXPLICIT, PROGRAMMABLE_BLENDING):
        direct = translate(tmp_path, source, "metal")
        crossgl = tmp_path / "shader.metal"
        crossgl.write_text(source)
        text = crosstl.translate(str(crossgl), "cgl", format_output=False)
        assert translate(tmp_path, text, "metal", "cgl") == direct


def test_colour_inputs_keep_their_raster_order_group(tmp_path):
    output = translate(tmp_path, PROGRAMMABLE_BLENDING, "metal")
    assert re.search(
        r"half4 albedo \[\[raster_order_group\(1\)\]\] \[\[color\(0\)\]\];", output
    )
    assert re.search(
        r"float depth \[\[raster_order_group\(0\)\]\] \[\[color\(1\)\]\];", output
    )


def test_colour_index_from_an_enumerator_expression(tmp_path):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    typedef enum Slots { Light = 0, First, Albedo = First, Normals, Last = Normals + 1 } Slots;
    fragment half4 shade(half4 a [[color(Albedo)]], half4 b [[color(Last)]]) { return a + b; }
    """
    output = translate(tmp_path, source, "metal")
    assert "half4 a [[color(1)]], half4 b [[color(3)]]" in output


def test_pixel_data_type_of_a_buffer_member_keeps_its_storage(tmp_path):
    output = translate(tmp_path, BUFFER_FORMAT, "metal")
    assert "rgba8unorm<half4> color;" in output


@pytest.mark.parametrize("target", OTHER_TARGETS)
@pytest.mark.parametrize("source", (IMPLICIT, EXPLICIT), ids=("implicit", "explicit"))
def test_other_targets_refuse_imageblocks(tmp_path, source, target):
    with pytest.raises(ImageblockUnsupportedError, match="tile memory"):
        translate(tmp_path, source, target)


@pytest.mark.parametrize("target", ("opengl", "vulkan", "wgsl", "slang", "cuda"))
def test_other_targets_refuse_pixel_formats(tmp_path, target):
    with pytest.raises(ImageblockUnsupportedError, match="pixel data type"):
        translate(tmp_path, BUFFER_FORMAT, target)


def test_unknown_pixel_format_of_a_member_is_refused(tmp_path):
    text = """
    shader main {
        struct Texel { vec3 color @pixel_format(rgba8unorm); }
        compute {
            void main(RWStructuredBuffer<Texel> texels @buffer(0), uvec3 id @gl_GlobalInvocationID) {
                texels[id.x].color = vec3(1.0);
            }
        }
    }
    """
    with pytest.raises(TranslationDiagnostic, match="no pixel data type"):
        translate(tmp_path, text, "metal", "cgl")


@pytest.mark.parametrize(
    "body",
    (
        "kernel void k(device rgba8unorm<half4>* p [[buffer(0)]]) { p[0] = half4(0.0h); }",
        "struct S { half4 a; };\n"
        "kernel void k(imageblock<S, imageblock_layout_explicit> b, ushort2 at "
        "[[thread_position_in_threadgroup]]) { b.slice(b.data(at)->a); }",
    ),
    ids=("pointer-to-pixel-format", "slice"),
)
def test_forms_without_crossgl_are_refused(tmp_path, body):
    source = f"#include <metal_stdlib>\nusing namespace metal;\n{body}\n"
    with pytest.raises(MetalImportRefused, match="CrossGL"):
        translate(tmp_path, source, "metal")


@pytest.mark.parametrize("name", ("popcount", "reverse_bits"))
@pytest.mark.parametrize("element", ("ushort", "short", "uchar"))
def test_bit_functions_of_narrow_buffer_elements(tmp_path, name, element):
    source = f"""
    #include <metal_stdlib>
    using namespace metal;
    kernel void k(device {element}* p [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
        p[i] = {name}(p[i]);
    }}
    """
    output = translate(tmp_path, source, "metal")
    assert re.search(rf"p\[i\] = ({element}\()?{name}\(({element}\()?p\[i\]", output)


@pytest.mark.parametrize("layout", (", imageblock_layout_implicit", ""))
def test_attachments_that_an_enumeration_numbers(tmp_path, layout):
    source = f"""
    #include <metal_stdlib>
    using namespace metal;
    enum Target {{ Lighting = 0, Depth = 2 }};
    struct Pixel {{ half4 lighting [[color(Lighting)]]; float depth [[color(Depth)]]; }};
    kernel void nearest(imageblock<Pixel{layout}> tile, threadgroup float* lowest [[threadgroup(0)]],
                        ushort2 at [[thread_position_in_threadgroup]]) {{
        lowest[0] = tile.read(at).depth;
    }}
    """
    output = translate(tmp_path, source, "metal")
    assert "half4 lighting [[color(0)]];" in output
    assert "float depth [[color(2)]];" in output
    assert "[[attribute(" not in output
