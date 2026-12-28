"""Metal 1D kernel sampling at a provable base level."""

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused
from tests.metal_compute_dispatch import compile_metal_library
from tools.coverage import probes
from tools.coverage.model import Feature

KERNEL = """shader Levels {
    sampler1D tex;
    sampler samp;
    image1D output;
    void setLevel(inout float level) { level = 1.0; }

    compute {
        void main(uvec3 id @ gl_GlobalInvocationID) {
            float lod = 0.0;
            imageStore(output, 0, textureLod(tex, samp, 0.5, lod));
        }
    }
}"""


def _metal(tmp_path, source, suffix="cgl"):
    path = tmp_path / f"level.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


def _rust_array(tmp_path):
    feature = Feature("rust", "resource", "texture-1d-array", None)
    source = probes.build(feature, "rust").source
    assert "OpImageSampleExplicitLod" in source
    return _metal(tmp_path, source, "rs")


def test_rust_explicit_base_level_keeps_the_array_layer_and_sampler(tmp_path):
    code = _rust_array(tmp_path)
    assert "texture1d_array<float> tex [[texture(3)]]" in code
    assert "sampler sampler_ [[sampler(4)]]" in code
    assert "float2 coordinate = float2(fin[i], 1.0);" in code
    assert (
        "tex.sample(sampler_, coordinate.x, uint(rint(clamp(float(coordinate.y),"
        in code
    )
    assert "level(" not in code


def test_metal_compiles_the_rust_array_sample(tmp_path):
    compile_metal_library(
        _rust_array(tmp_path), tmp_path, "CROSSTL_REQUIRE_METAL_BASE_LEVEL"
    )


def test_kernel_uses_the_base_level_for_a_single_read_of_zero(tmp_path):
    assert "tex.sample(samp, 0.5)" in _metal(tmp_path, KERNEL)


@pytest.mark.parametrize(
    "declaration",
    [
        "float lod = 0.25;",
        "float lod = float(id.x);",
        "float lod = 0.0; lod = 1.0;",
        "float lod = 0.0; if (id.x == 1u) { lod += 1.0; }",
        "float lod = 0.0; setLevel(lod);",
        "float lod = 0.0; lod++;",
    ],
)
def test_kernel_keeps_unproven_levels_guarded(tmp_path, declaration):
    with pytest.raises(MetalLoweringRefused, match="supports only implicit sampling"):
        _metal(tmp_path, KERNEL.replace("float lod = 0.0;", declaration))


@pytest.mark.parametrize(
    "body",
    [
        "if (id.x > 0u) { float lod = 1.0; SAMPLE }",
        "for (int j = 0; j < 2; ++j) { SAMPLE lod = 1.0; }",
    ],
)
def test_a_shadow_or_a_write_in_a_later_iteration_invalidates_the_zero(tmp_path, body):
    sample = "imageStore(output, 0, textureLod(tex, samp, 0.5, lod));"
    source = KERNEL.replace(sample, body.replace("SAMPLE", sample))
    with pytest.raises(MetalLoweringRefused, match="supports only implicit sampling"):
        _metal(tmp_path, source)


def test_a_local_zero_level_still_cannot_select_the_fragment_filter(tmp_path):
    source = """shader Fragment {
        sampler1D tex;
        sampler samp;
        fragment {
            vec4 main() @gl_FragColor {
                float lod = 0.0;
                return textureLod(tex, samp, 0.5, lod);
            }
        }
    }"""
    with pytest.raises(MetalLoweringRefused, match="supports only implicit sampling"):
        _metal(tmp_path, source)


def test_2d_textures_keep_their_explicit_level(tmp_path):
    source = KERNEL.replace("sampler1D", "sampler2D").replace(
        "0.5, lod", "vec2(0.5), lod"
    )
    assert "level(lod)" in _metal(tmp_path, source)
