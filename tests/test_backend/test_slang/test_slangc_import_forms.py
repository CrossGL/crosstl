"""Slang constructs whose CrossGL import follows slangc: pi functions, inferred image formats, separate textures.

* Outside Metal, Slang's core module defines ``sinpi(x)``, ``cospi(x)`` and ``tanpi(x)`` as ``sin``, ``cos`` and
  ``tan`` of ``T.getPi() * x`` (``hlsl.meta.slang``, Slang v2026.20), not as CrossGL's exact ``sinpi``.
* A typed storage texture without ``[format(...)]`` takes the format slangc infers from its element type
  (``slang_image_format_inference``): ``RWTexture2D<uint>`` is ``r32ui`` and ``RWTexture2D<unorm float4>``
  ``rgba8``.
* ``Texture2D`` and the other ``Texture*`` types are images without a sampler, CrossGL's ``texture2D``; only
  ``Sampler2D`` and the other combined types are ``sampler2D``.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.slang.slang_image_format_inference import (
    slang_inferred_image_format,
)


def import_slang(tmp_path, source, backend="cgl"):
    path = tmp_path / "probe.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


PI_FUNCTIONS = """RWStructuredBuffer<float2> outf;
RWStructuredBuffer<double> outd;
float sinpi_twice(float x) { return 2.0 * sinpi(x); }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float2 a0 = outf[0];
    outf[1] = sinpi(a0) + cospi(a0 + 1.0) + tanpi(a0.x) + sinpi_twice(a0.y);
    double d = outd[0];
    outd[1] = sinpi(d) + cospi(outd[2]) + tanpi(-d) + sinpi(1.0l);
}
"""


def test_pi_functions_import_as_the_core_module_defines_them(tmp_path):
    crossgl = import_slang(tmp_path, PI_FUNCTIONS)
    assert (
        "outf[1] = sin(3.14159274 * a0) + cos(3.14159274 * (a0 + 1.0)) + tan(3.14159274 * a0.x)"
        in crossgl
    )
    # double arguments take the binary64 value of pi, as double.getPi() is.
    assert "sin(3.141592653589793 * d) + cos(3.141592653589793 * outd[2])" in crossgl
    assert "tan(3.141592653589793 * -d)" in crossgl
    assert "sin(3.141592653589793 * double(1.0))" in crossgl
    assert "return 2.0 * sin(3.14159274 * x);" in crossgl
    assert "sinpi(" not in crossgl.replace("sinpi_twice(", "")


def test_double_suffixed_literals_import_as_double_constants(tmp_path):
    # slangc types 1.0l, 2.5L and 0.1lf as double; CrossGL rounds a double constructor's literal to double.
    source = """RWStructuredBuffer<double> outd;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { outd[0] = 1.0l + 2.5L + outd[1] * 0.1lf; }
"""
    crossgl = import_slang(tmp_path, source)
    assert "outd[0] = double(1.0) + double(2.5) + outd[1] * double(0.1);" in crossgl


def test_a_user_function_named_sinpi_is_called(tmp_path):
    source = """RWStructuredBuffer<float> outp;
float sinpi(float x) { return x; }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { outp[0] = sinpi(outp[1]); }
"""
    crossgl = import_slang(tmp_path, source)
    assert "3.14159274" not in crossgl


# Every element type slangc 2026.20 accepts in a RWTexture2D, with the format its SPIR-V declares (None: Unknown).
SLANGC_FORMATS = {
    "uint": "r32ui",
    "uint2": "rg32ui",
    "uint3": None,
    "uint4": "rgba32ui",
    "int": "r32i",
    "int2": "rg32i",
    "int3": None,
    "int4": "rgba32i",
    "int8_t": "r8i",
    "int8_t2": "rg8i",
    "uint8_t": "r8ui",
    "uint8_t4": "rgba8ui",
    "int16_t": "r16i",
    "int16_t4": "rgba16i",
    "uint16_t": "r16ui",
    "uint16_t2": "rg16ui",
    "uint16_t3": None,
    "int64_t": "r64i",
    "uint64_t": "r64ui",
    "int64_t2": None,
    "half": "r16f",
    "half2": "rg16f",
    "half3": None,
    "half4": "rgba16f",
    "float": None,
    "float2": None,
    "float3": None,
    "float4": None,
    "double": None,
    "unorm float": "r8",
    "unorm float2": "rg8",
    "unorm float3": "rgba8",
    "unorm float4": "rgba8",
    "snorm float": "r8_snorm",
    "snorm float2": "rg8_snorm",
    "snorm float4": "rgba8_snorm",
    "unorm half4": "rgba8",
    "snorm half": "r8_snorm",
    "vector<uint, 2>": "rg32ui",
}


@pytest.mark.parametrize("element, expected", sorted(SLANGC_FORMATS.items()))
def test_inferred_formats_are_the_formats_slangc_declares(element, expected):
    assert slang_inferred_image_format(element) == expected


@pytest.mark.parametrize(
    "element", ["uint", "int2", "half4", "unorm float4", "snorm float2"]
)
def test_inferred_formats_match_slangc_spirv(tmp_path, element):
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is required")
    source = tmp_path / "image.slang"
    source.write_text(
        f"RWTexture2D<{element}> img;\n"
        '[shader("compute")]\n[numthreads(1, 1, 1)]\n'
        "void main(uint3 id : SV_DispatchThreadID) { img[id.xy] = img[id.xy + 1]; }\n"
    )
    listing = subprocess.run(
        [
            slangc,
            str(source),
            "-target",
            "spirv-asm",
            "-entry",
            "main",
            "-stage",
            "compute",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    image = next(line for line in listing.splitlines() if "OpTypeImage" in line)
    spirv_format = image.split()[-1]
    assert spirv_format.lower() == slang_inferred_image_format(element).replace("_", "")


STORAGE_IMAGES = """RWTexture2D<uint> counts;
RWTexture2D<unorm float4> colors;
RWTexture2D<half2> pairs;
RWTexture2D<float2> floats;
[format("unknown")] RWTexture2D<uint> unknown;
[format("r32f")] RWTexture2D<float> explicit;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    counts[id.xy] = counts[id.xy] + 1u;
    colors[id.xy] = float4(1.0, 0.0, 0.0, 1.0);
    pairs[id.xy] = pairs[id.xy];
    floats[id.xy] = float2(1.0, 0.0);
    unknown[id.xy] = 2u;
    explicit[id.xy] = 3.0;
}
"""


def test_storage_textures_without_a_format_import_the_inferred_format(tmp_path):
    crossgl = import_slang(tmp_path, STORAGE_IMAGES)
    assert "uimage2D counts @format(r32ui);" in crossgl
    assert "image2D colors @format(rgba8);" in crossgl
    assert "image2D pairs @format(rg16f);" in crossgl
    # slangc leaves 32-bit float elements and an explicit unknown format to the view bound at run time.
    assert "image2D floats @format(unknown) @texel(vec2);" in crossgl
    assert "uimage2D unknown @format(unknown) @texel(uint);" in crossgl
    assert "image2D explicit @format(r32f);" in crossgl


def test_inferred_formats_reach_spirv(tmp_path):
    spirv = import_slang(tmp_path, STORAGE_IMAGES, backend="vulkan")
    formats = [line.split()[-1] for line in spirv.splitlines() if "OpTypeImage" in line]
    assert "R32ui" in formats
    assert "Rgba8" in formats
    assert "Rg16f" in formats


SHARED_SAMPLER = """RWStructuredBuffer<float> fin;
RWStructuredBuffer<float> outp;
Texture2D<float4> texa;
Texture2D<float4> texb;
SamplerState smp;
Sampler2D combined;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    float2 uv = float2(fin[i], 0.5);
    outp[i] = texa.SampleLevel(smp, uv, 0.0).x + texb.SampleLevel(smp, uv, 0.0).y
        + combined.SampleLevel(uv, 0.0).z;
}
"""


def test_textures_import_as_images_without_samplers(tmp_path):
    crossgl = import_slang(tmp_path, SHARED_SAMPLER)
    assert "texture2D texa;" in crossgl
    assert "texture2D texb;" in crossgl
    assert "sampler smp;" in crossgl
    assert "sampler2D combined;" in crossgl
    assert "textureLod(texa, smp, uv, 0.0).x" in crossgl


def test_a_shared_sampler_stays_one_spirv_sampler(tmp_path):
    spirv = import_slang(tmp_path, SHARED_SAMPLER, backend="vulkan")
    assert spirv.count("OpTypeSampler") == 1
    assert spirv.count("OpSampledImage") == 2
