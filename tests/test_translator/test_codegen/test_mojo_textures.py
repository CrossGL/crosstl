"""Textures, samplers and storage images in Mojo output."""

import subprocess

import pytest

from crosstl.translator.codegen.mojo_codegen import MojoCodeGen
from crosstl.translator.codegen.mojo_texture_runtime import (
    MOJO_TEXTURE_RUNTIME,
    image_format_code,
    mojo_runtime_source,
)
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.refusals import MojoRefusal
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler


def mojo(source):
    return MojoCodeGen().generate(Parser(Lexer(source).tokens).parse())


SAMPLING = """
shader Sampling {
    sampler2D albedo;
    vec4 filtered(vec2 at) { return texture(albedo, at); }
    vec4 level(vec2 at, float lod) { return textureLod(albedo, at, lod); }
    vec4 gathered(vec2 at) { return textureGather(albedo, at, 2); }
    vec4 fetched(ivec2 at) { return texelFetch(albedo, at, 1); }
    ivec2 extent(int lod) { return textureSize(albedo, lod); }
    int levels() { return textureQueryLevels(albedo); }
}
"""

IMAGES = """
shader Images {
    compute {
        layout(local_size_x = 1) in;
        layout(rgba8) uniform image2D color;
        layout(r32ui) uniform uimage2D counts;
        void main() {
            ivec2 at = ivec2(1, 0);
            vec4 texel = imageLoad(color, at);
            imageStore(color, at, texel);
            uint count = imageLoad(counts, at).x;
            uint before = imageAtomicAdd(counts, at, count);
        }
    }
}
"""


def test_a_module_scope_texture_is_an_argument_of_every_function_that_reads_it():
    code = mojo(SAMPLING)

    assert "def filtered(at: SIMD[DType.float32, 2], albedo: Texture2D)" in code
    assert "return sample(albedo, at)" in code
    assert (
        'comptime Texture2D = CrossGLTexture["Texture2D", DType.float32, 2, False, False]'
        in code
    )
    # Mojo has no module-scope variables and no @value structures.
    assert "\nvar " not in code
    assert "@value" not in code


def test_only_the_runtime_parts_a_program_uses_are_written():
    code = mojo("""
        shader Fetch {
            sampler2D map;
            vec4 texel(ivec2 at) { return texelFetch(map, at, 0); }
        }
        """)

    assert "struct CrossGLTexture[" in code
    assert "def _crossgl_gather" not in code
    assert "def _crossgl_atomic_texel" not in code
    assert "def _crossgl_cube_face" not in code
    assert mojo_runtime_source(set()) == ""


def test_runtime_parts_bring_the_parts_they_call():
    for part in MOJO_TEXTURE_RUNTIME:
        source = mojo_runtime_source({part})
        for name in (
            "_crossgl_cube_face",
            "_crossgl_texel_place",
            "_crossgl_image_texel",
        ):
            if f"{name}(" in source or f"{name}[" in source:
                assert f"def {name}" in source, (part, name)


def test_image_formats_are_set_where_the_kernel_starts():
    code = mojo(IMAGES)

    assert f"color.format = {image_format_code('rgba8', 'DType.float32')}" in code
    assert "image_store(color, at, texel)" in code
    assert (
        "var before: UInt32 = _crossgl_image_atomic_add_UImage2D_SIMD_DType_int32_2_UInt32"
        "(counts, at, count)" in code
    )


@pytest.mark.parametrize(
    "image_format, count, encoding, bits",
    [
        ("rgba8", 4, 1, 8),
        ("rg16_snorm", 2, 2, 16),
        ("rgba16f", 4, 3, 16),
        ("r11f_g11f_b10f", 3, 4, None),
    ],
)
def test_image_format_codes_hold_channels_encoding_and_bits(
    image_format, count, encoding, bits
):
    code = image_format_code(image_format, "DType.float32")

    assert code & 15 == count
    assert (code >> 4) & 15 == encoding
    if bits is not None:
        assert code >> 8 == bits


def test_loads_give_leading_components_where_fewer_are_wanted():
    code = mojo("""
        shader Narrow {
            compute {
                layout(local_size_x = 1) in;
                uniform uimage2D ids;
                uniform image2D weights;
                void main() {
                    ivec2 at = ivec2(0, 0);
                    uint id = imageLoad(ids, at);
                    float number = float(imageLoad(ids, at));
                    uint chosen = id > 2u ? imageLoad(ids, at) : 3u;
                    imageStore(weights, at, number);
                }
            }
        }
        """)

    assert "var id: UInt32 = image_load(ids, at)[0]" in code
    assert "var number: Float32 = Float32(image_load(ids, at)[0])" in code
    assert "image_load(ids, at)[0] if" in code
    assert "image_store(weights, at, SIMD[DType.float32, 4](number))" in code


def test_operands_convert_between_integers_and_to_float_but_not_from_float():
    template = """
        shader Operands {{
            sampler2D map;
            vec4 read(ivec2 at, {} level) {{ return {}; }}
        }}
        """

    assert "texel_fetch(map, at, Int32(level))" in mojo(
        template.format("uint", "texelFetch(map, at, level)")
    )
    assert "Float32(level)" in mojo(
        template.format("int", "textureLod(map, vec2(at), level)")
    )
    with pytest.raises(MojoRefusal, match="lod_or_sample.*must be Int32"):
        mojo(template.format("float", "texelFetch(map, at, level)"))


def test_gather_methods_read_the_component_they_name():
    code = mojo("""
        float4 green(Texture2D<float4> map, SamplerState state, float2 at) {
            return map.GatherGreen(state, at);
        }
        float4 alpha(Texture2D<float4> map, SamplerState state, float2 at) {
            return map.GatherAlpha(state, at, int2(1, 0));
        }
        """)

    assert "(map, state, at, 1)" in code
    assert "(map, state, at, SIMD[DType.int32, 2](1, 0), 3)" in code


def test_gathering_a_component_a_depth_texture_lacks_is_refused():
    with pytest.raises(MojoRefusal, match="GatherCmpAlpha"):
        mojo("""
            float4 shade(sampler2DShadow map, SamplerState state, float2 at) {
                return map.GatherCmpAlpha(state, at, 0.5);
            }
            """)


def test_a_structure_of_textures_is_passed_by_value():
    code = mojo("""
        struct Material {
            Texture2D<float4> maps[2];
            SamplerState state;
        };
        Material material;
        float4 shade(float2 at, int slot) {
            return material.maps[slot].Sample(material.state, at);
        }
        """)

    assert "slot: Int32, material: Material) -> SIMD[DType.float32, 4]:" in code
    assert "\nvar " not in code


NATIVE = """
def main():
    var memory = alloc[SIMD[DType.float32, 4]](5)
    for texel in range(4):
        memory[texel] = SIMD[DType.float32, 4](Float32(texel), Float32(texel) * 2.0, Float32(texel) * 3.0, 1.0)
    memory[4] = SIMD[DType.float32, 4](9.0, 8.0, 7.0, 6.0)
    var texels = memory.unsafe_origin_cast[MutUntrackedOrigin]()
    var smooth = Sampler(True, True, True, 0, 0, 0)
    var map = Texture2D(texels, 2, 2, levels=2, sampler=smooth)
    print(filtered(SIMD[DType.float32, 2](0.25, 0.25), map))
    print(level(SIMD[DType.float32, 2](0.5, 0.5), 0.0, map))
    print(level(SIMD[DType.float32, 2](0.5, 0.5), 0.5, map))
    print(gathered(SIMD[DType.float32, 2](0.5, 0.5), map))
    print(fetched(SIMD[DType.int32, 2](0, 0), map))
    print(fetched(SIMD[DType.int32, 2](5, 0), map))
    print(extent(1, map), levels(map))
    print(filtered(SIMD[DType.float32, 2](0.5, 0.5), Texture2D()))
"""


def test_texture_reads_give_the_filtered_values(tmp_path):
    compiler = find_mojo_compiler()
    if compiler is None:
        pytest.skip("Mojo is not installed")
    path = tmp_path / "sampling.mojo"
    path.write_text(mojo(SAMPLING) + NATIVE)
    result = subprocess.run(
        [compiler, "run", str(path)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "[0.0, 0.0, 0.0, 1.0]",
        "[1.5, 3.0, 4.5, 1.0]",
        "[5.25, 5.5, 5.75, 3.5]",
        "[6.0, 9.0, 3.0, 0.0]",
        "[9.0, 8.0, 7.0, 6.0]",
        "[0.0, 0.0, 0.0, 0.0]",
        "[1, 1] 2",
        "[0.0, 0.0, 0.0, 0.0]",
    ]
