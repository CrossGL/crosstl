"""WGSL output names a texel format for every storage image.

A WGSL storage texture declares its texel format (WGSL section 6.5.5), while an HLSL typed UAV, a Slang
``RWTexture2D<T>``, a Metal texture or an unformatted GLSL image leaves it to the bound view
(``@format(unknown)`` in CrossGL). Such an image takes the 32-bit format of its texel type, as slangc writes for
WGSL, and an image that names its format keeps it.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_storage_texel_formats import (
    WGSL_STORAGE_TEXEL_FORMATS,
)
from crosstl.translator.validation import IMAGE_FORMAT_METADATA_NAMES
from crosstl.translator.wide_image_types import WIDE_FORMAT_SCALARS


def naga_checked(tmp_path, wgsl):
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(wgsl)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
    return wgsl


def translate(tmp_path, source, suffix):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    output = crosstl.translate(str(path), backend="wgsl", format_output=False)
    return naga_checked(tmp_path, output)


def crossgl_image(declaration, value):
    return f"""shader Probe {{
    {declaration}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            imageStore(img, p, imageLoad(img, p) + {value});
        }}
    }}
}}
"""


@pytest.mark.parametrize(
    "declaration, value, expected",
    [
        ("image2D img @format(unknown);", "vec4(1.0)", "rgba32float"),
        ("image2D img;", "vec4(1.0)", "rgba32float"),
        ("iimage2D img @format(unknown);", "ivec4(1)", "rgba32sint"),
        ("uimage2D img @format(unknown);", "uvec4(1u)", "rgba32uint"),
        ("image2D img @format(unknown) @texel(float);", "vec4(1.0)", "r32float"),
        ("image2D img @format(unknown) @texel(vec2);", "vec4(1.0)", "rg32float"),
        # WGSL has no three-channel storage format; slangc also writes rgba32float.
        ("image2D img @format(unknown) @texel(vec3);", "vec4(1.0)", "rgba32float"),
        ("image2D img @format(unknown) @texel(vec4);", "vec4(1.0)", "rgba32float"),
        ("iimage2D img @format(unknown) @texel(ivec2);", "ivec4(1)", "rg32sint"),
        ("uimage2D img @format(unknown) @texel(uint);", "uvec4(1u)", "r32uint"),
        ("image2D img @format(rgba16f);", "vec4(1.0)", "rgba16float"),
        ("uimage2D img @format(r32ui);", "uvec4(1u)", "r32uint"),
        ("image2D img @rgba8;", "vec4(1.0)", "rgba8unorm"),
        ("image2D img @rgba8_snorm;", "vec4(1.0)", "rgba8snorm"),
    ],
)
def test_storage_image_texel_format(tmp_path, declaration, value, expected):
    wgsl = translate(tmp_path, crossgl_image(declaration, value), ".cgl")

    assert f"var img: texture_storage_2d<{expected}, read_write>;" in wgsl


def test_every_crossgl_image_format_has_a_wgsl_texel_format():
    # naga has texels of unsigned 64-bit integers only.
    assert set(WGSL_STORAGE_TEXEL_FORMATS) == IMAGE_FORMAT_METADATA_NAMES - {"r64i"}


# Images of 64-bit integers have atomic operations only: tests/test_translator/test_wide_images.py.
@pytest.mark.parametrize(
    "image_format", sorted(IMAGE_FORMAT_METADATA_NAMES - set(WIDE_FORMAT_SCALARS))
)
def test_named_formats_validate(tmp_path, image_format):
    wgsl_format = WGSL_STORAGE_TEXEL_FORMATS[image_format]
    if wgsl_format.endswith("uint"):
        image_type, value = "uimage2D", "uvec4(1u)"
    elif wgsl_format.endswith("sint"):
        image_type, value = "iimage2D", "ivec4(1)"
    else:
        image_type, value = "image2D", "vec4(1.0)"
    shader = crossgl_image(f"{image_type} img @format({image_format});", value)
    wgsl = translate(tmp_path, shader, ".cgl")

    assert f"texture_storage_2d<{wgsl_format}, read_write>" in wgsl


@pytest.mark.parametrize(
    "declaration, message",
    [
        (
            "image2D img @format(unknown) @texel(unorm, vec4);",
            r"@texel\(unorm, vec4\) leaves the channel width to the bound view",
        ),
        (
            "image2D img @format(unknown) @texel(snorm, float);",
            r"@texel\(snorm, float\) leaves the channel width to the bound view",
        ),
        (
            "uimage2D img @format(unknown) @texel(vec4);",
            "its @texel type holds float components, but uimage2d holds uint texels",
        ),
        (
            "uimage2D img @format(rgba32f);",
            "its format rgba32f holds float texels, but uimage2d holds uint texels",
        ),
    ],
)
def test_unrepresentable_texels_are_refused(tmp_path, declaration, message):
    with pytest.raises(ValueError, match=message):
        translate(tmp_path, crossgl_image(declaration, "vec4(1.0)"), ".cgl")


HLSL_TYPED_UAVS = """RWTexture2D<float4> img : register(u0);
RWTexture2D<uint> counts : register(u1);
RWTexture3D<int2> pairs : register(u2);
RWTexture2DArray<float> layers : register(u3);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    img[id.xy] = img[id.xy] * 2.0;
    counts[id.xy] = counts[id.xy] + 1u;
    pairs[id] = pairs[id] + int2(1, 2);
    layers[id] = layers[id] + 0.5;
}
"""


def test_hlsl_typed_uavs_take_the_32_bit_format_of_their_element(tmp_path):
    wgsl = translate(tmp_path, HLSL_TYPED_UAVS, ".hlsl")

    assert "var img: texture_storage_2d<rgba32float, read_write>;" in wgsl
    assert "var counts: texture_storage_2d<r32uint, read_write>;" in wgsl
    assert "var pairs: texture_storage_3d<rg32sint, read_write>;" in wgsl
    assert "var layers: texture_storage_2d_array<r32float, read_write>;" in wgsl


SLANG_TEXTURES = """RWTexture2D<float2> a;
RWTexture1D<uint4> b;
[shader("compute")][numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    a[id.xy] = a[id.xy] + float2(1.0, 2.0);
    b[id.x] = b[id.x] + uint4(1u);
}
"""


def test_slang_textures_take_the_formats_slangc_writes(tmp_path):
    wgsl = translate(tmp_path, SLANG_TEXTURES, ".slang")

    assert "var a: texture_storage_2d<rg32float, read_write>;" in wgsl
    assert "var b: texture_storage_1d<rgba32uint, read_write>;" in wgsl


def test_hlsl_unorm_uav_is_refused(tmp_path):
    path = tmp_path / "probe.hlsl"
    path.write_text(
        "RWTexture2D<unorm float4> img : register(u0);\n"
        "[numthreads(1, 1, 1)]\n"
        "void main(uint3 id : SV_DispatchThreadID) { img[id.xy] = img[id.xy] * 0.5; }\n"
    )
    with pytest.raises(ValueError, match="leaves the channel width to the bound view"):
        crosstl.translate(str(path), backend="wgsl")


ONE_CHANNEL_TEXELS = """shader Probe {
    image2D a @format(r32f);
    image2D b @format(rg32f);
    uimage2D c @format(r32ui);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            float v = imageLoad(a, p);
            imageStore(a, p, v + 1.0);
            vec2 w = imageLoad(b, p);
            imageStore(b, p, vec4(w * 2.0, 0.0, 1.0));
            imageStore(c, p, imageLoad(c, p).x + 1u);
            imageStore(c, p, 7);
        }
    }
}
"""


def test_texels_narrower_than_four_components(tmp_path):
    # CrossGL reads the leading components of a texel into a narrower value and stores a scalar into the first
    # channel, as GLSL output does; WGSL's textureLoad and textureStore take four components.
    wgsl = translate(tmp_path, ONE_CHANNEL_TEXELS, ".cgl")

    assert "var v: f32 = textureLoad(a, p).x;" in wgsl
    assert "textureStore(a, p, vec4<f32>((v + 1.0)));" in wgsl
    assert "var w: vec2<f32> = textureLoad(b, p).xy;" in wgsl
    assert "textureStore(c, p, vec4<u32>((textureLoad(c, p).x + 1u)));" in wgsl
    assert "textureStore(c, p, vec4<u32>(u32(7)));" in wgsl


def test_two_component_store_is_refused(tmp_path):
    shader = ONE_CHANNEL_TEXELS.replace("vec4(w * 2.0, 0.0, 1.0)", "w * 2.0")
    with pytest.raises(ValueError, match="has 2 components"):
        translate(tmp_path, shader, ".cgl")


def test_vector_to_scalar_conversion_keeps_the_first_component(tmp_path):
    shader = """shader Probe {
    buffer float* outp;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            vec4 v = vec4(1.0, 2.0, 3.0, 4.0);
            ivec3 n = ivec3(5, 6, 7);
            outp[0] = float(v);
            outp[1] = float(n);
        }
    }
}
"""
    wgsl = translate(tmp_path, shader, ".cgl")

    assert "outp[0] = f32(v.x);" in wgsl
    assert "outp[1] = f32(n.x);" in wgsl
