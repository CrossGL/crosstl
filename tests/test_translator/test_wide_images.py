"""Images whose texels are 64-bit integers, as visibility buffers use them."""

import re
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_memory_views import _assembly, _vulkan_runtime
from tools.coverage import validators

GLSL = """#version 460
#extension GL_EXT_shader_image_int64 : require
#extension GL_ARB_gpu_shader_int64 : require
layout(local_size_x = 1) in;
layout(r64ui, binding = 0) uniform u64image2D image;
layout(binding = 1) buffer O { uint64_t o[]; };
void main() {
    uint64_t depth = 7ul << 40;
    o[0] = imageAtomicMax(image, ivec2(0, 0), depth | 3ul);
    imageAtomicMax(image, ivec2(0, 0), 9ul);
    o[1] = imageLoad(image, ivec2(0, 0)).x;
    o[2] = imageAtomicExchange(image, ivec2(1, 0), 0x123456789abcul);
    o[3] = imageAtomicCompSwap(image, ivec2(1, 0), 0x123456789abcul, 5ul);
    imageStore(image, ivec2(0, 1), u64vec4(imageLoad(image, ivec2(1, 0)).x + depth));
    o[4] = imageAtomicAdd(image, ivec2(0, 1), 1ul);
    o[5] = imageLoad(image, ivec2(0, 1)).x;
    o[6] = uint64_t(imageSize(image).x);
}
"""
HLSL = """RWTexture2D<uint64_t> image : register(u0);
RWStructuredBuffer<uint64_t> o : register(u1);
[numthreads(1, 1, 1)] void main() {
    uint64_t depth = 7ull << 40;
    uint64_t old;
    InterlockedMax(image[uint2(0, 0)], depth | 3, old);
    o[0] = old;
    InterlockedMax(image[uint2(0, 0)], 9ull);
    o[1] = image[uint2(0, 0)];
    InterlockedExchange(image[uint2(1, 0)], 0x123456789abcull, old);
    o[2] = old;
    InterlockedCompareExchange(image[uint2(1, 0)], 0x123456789abcull, 5ull, old);
    o[3] = old;
    image[uint2(0, 1)] = image[uint2(1, 0)] + depth;
    InterlockedAdd(image[uint2(0, 1)], 1ull, old);
    o[4] = old;
    o[5] = image.Load(int2(0, 1));
    uint width, height;
    image.GetDimensions(width, height);
    o[6] = width;
}
"""
SLANG = '[format("r64ui")] ' + HLSL.replace(
    "[numthreads", '[shader("compute")] [numthreads'
)
SHAPES = """RWBuffer<uint64_t> texels;
RWTexture1D<int64_t> line_;
RWTexture2DArray<int64_t> layers;
RWTexture3D<uint64_t> volume;
RWTexture2D<uint64_t> many[3];
RWStructuredBuffer<uint64_t> o;
uint64_t read(RWTexture2D<uint64_t> image, int2 at) { return image[at]; }
[numthreads(1, 1, 1)] void main(uint i : SV_GroupIndex) {
    uint64_t old;
    InterlockedMax(texels[2], 1ull << 33, old);
    texels[3] = old;
    InterlockedOr(volume[int3(1, 1, 1)], 1ull);
    layers[int3(0, 1, 2)] -= 5;
    line_[1] = -3;
    many[0][int2(3, 3)]++;
    InterlockedCompareExchange(many[1][int2(1, 1)], 1ull, 2ull, old);
    o[0] = texels[1] + old + read(many[2], int2(0, 1)) + uint64_t(line_[i]);
}
"""
SOURCES = {"glsl": (GLSL, ".comp"), "hlsl": (HLSL, ".hlsl"), "slang": (SLANG, ".slang")}
TARGETS = ["opengl", "directx", "slang", "vulkan"]
LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}
DEPTH = 7 << 40
START = [1, 2, 3, 4]
EXPECTED = [1, DEPTH | 3, 2, 0x123456789ABC, DEPTH + 5, DEPTH + 6, 2]


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"wide{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _results(tmp_path, assembly):
    """The words that the program writes, with an image of two by two texels holding ``START``."""
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    (tmp_path / "wide.spvasm").write_text(assembly)
    module, words = tmp_path / "wide.spv", tmp_path / "words.bin"
    subprocess.run(
        ["spirv-as", str(tmp_path / "wide.spvasm"), "-o", str(module)], check=True
    )
    (tmp_path / "texels.bin").write_bytes(struct.pack("<4Q", *START))
    # Storage image, one descriptor, VK_FORMAT_R64_UINT, 2D image and view, two by two texels.
    (tmp_path / "resources").write_text("0 0 3 1 110 1 1 2 2 1 1 1 1 0 texels.bin\n")
    words.write_bytes(bytes(8 * len(EXPECTED)))
    entry = re.findall(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly)[-1]
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(module),
            entry,
            *("1", "1", "1"),
            f"1:inout:{words}",
            f"res:{tmp_path / 'resources'}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    if "VK_FORMAT_R64" in ran.stdout or "format" in ran.stdout:
        pytest.skip("the device has no images of 64-bit integers")
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return list(struct.unpack(f"<{len(EXPECTED)}Q", words.read_bytes()))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("language", SOURCES)
def test_atomics_loads_and_stores_keep_all_bits(tmp_path, language, target):
    code = _translate(tmp_path, *SOURCES[language], target)
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    result = validators.validate(name, code, "compute")
    assert result.accepted, f"{result.log}\n{code}"
    assert _results(tmp_path, _assembly(target, code)) == EXPECTED


@pytest.mark.parametrize("target", TARGETS)
def test_a_spirv_module_is_read(tmp_path, target):
    module = _translate(tmp_path, GLSL, ".comp", "vulkan")
    code = _translate(tmp_path, module, ".spvasm", target)
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    assert _results(tmp_path, _assembly(target, code)) == EXPECTED


@pytest.mark.parametrize("target", TARGETS)
def test_every_shape_of_image(tmp_path, target):
    code = _translate(tmp_path, SHAPES, ".hlsl", target)
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    result = validators.validate(name, code, "compute")
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize("target", ["cuda", "rust", "mojo"])
def test_other_targets_refuse_them(tmp_path, target):
    with pytest.raises(TranslationDiagnostic):
        _translate(tmp_path, HLSL, ".hlsl", target)


WGSL_SOURCE = """RWTexture2D<uint64_t> image;
RWStructuredBuffer<uint64_t> o;
[numthreads(1, 1, 1)] void main() {
    uint64_t depth = 7ull << 40;
    InterlockedMax(image[int2(0, 0)], depth | 3ull);
    InterlockedMax(image[int2(0, 0)], 9ull);
    o[0] = image[int2(0, 0)];
    image[int2(0, 1)] = o[0] + depth;
    InterlockedMin(image[int2(0, 1)], 13ull << 40);
    o[1] = image.Load(int2(0, 1));
    uint2 size;
    image.GetDimensions(size.x, size.y);
    o[2] = size.x + size.y;
}
"""


def test_wgsl_has_them_through_naga(tmp_path):
    code = _translate(tmp_path, WGSL_SOURCE, ".hlsl", "wgsl")
    assert "texture_storage_2d<r64uint, atomic>" in code
    if validators.missing("wgsl"):
        pytest.skip("no WGSL compiler")
    result = validators.validate("wgsl", code, "compute")
    assert result.accepted, f"{result.log}\n{code}"
    values = _results(tmp_path, _assembly("wgsl", code))
    assert values[:3] == [DEPTH | 3, 13 << 40, 4]


@pytest.mark.parametrize(
    "source, suffix, reason",
    [
        (GLSL, ".comp", "result of 'imageAtomicMax'"),
        (
            GLSL.replace("u64image2D", "i64image2D").replace("r64ui", "r64i"),
            ".comp",
            "64-bit",
        ),
        (
            "RWTexture2D<uint64_t> image;\n[numthreads(1, 1, 1)] void main() "
            "{ InterlockedAdd(image[int2(0, 0)], 1ull); }\n",
            ".hlsl",
            "imageAtomicAdd",
        ),
    ],
    ids=["result", "signed", "add"],
)
def test_wgsl_refuses_what_naga_lacks(tmp_path, source, suffix, reason):
    with pytest.raises(TranslationDiagnostic, match=reason):
        _translate(tmp_path, source, suffix, "wgsl")


@pytest.mark.parametrize("image", ["RWTexture2D<uint64_t2>", "Buffer<uint64_t>"])
def test_texels_without_a_format_are_refused(tmp_path, image):
    index = "0" if image.startswith("Buffer") else "int2(0, 0)"
    source = (
        f"{image} image;\nRWStructuredBuffer<uint64_t> o;\n"
        f"[numthreads(1, 1, 1)] void main() {{ o[0] = image[{index}].x; }}\n"
    )
    with pytest.raises(TranslationDiagnostic, match="64-bit"):
        _translate(tmp_path, source, ".hlsl", "vulkan")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source, suffix",
    [
        (
            "#version 460\n#extension GL_ARB_gpu_shader_int64 : require\n"
            "layout(local_size_x = 1) in;\n"
            "layout(r32ui, binding = 0) uniform uimage2D unused;\n"
            "layout(binding = 1) buffer O { uint64_t o[]; };\n"
            "void main() { o[0] = 1ul << 40; o[1] = 0xFFFFFFFFFFFFFFFFul >> 1;"
            " o[2] = uint64_t(-5l); o[3] = 017ul; }\n",
            ".comp",
        ),
        (
            "RWTexture2D<uint> unused : register(u0);\n"
            "RWStructuredBuffer<uint64_t> o : register(u1);\n"
            "[numthreads(1, 1, 1)] void main() { o[0] = 1ull << 40;"
            " o[1] = 0xFFFFFFFFFFFFFFFFull >> 1; o[2] = uint64_t(-5ll); o[3] = 017ull; }\n",
            ".hlsl",
        ),
    ],
    ids=["glsl", "hlsl"],
)
def test_64_bit_literals_keep_their_width(tmp_path, target, source, suffix):
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    code = _translate(tmp_path, source, suffix, target)
    results = _results(tmp_path, _assembly(target, code))
    assert results[:4] == [1 << 40, (1 << 63) - 1, (1 << 64) - 5, 15]


HELPER_SOURCE = """RWTexture2D<uint64_t> image : register(u0);
RWTexture2DArray<uint64_t> layers : register(u1);
void put(RWTexture2D<uint64_t> texels, int2 at, uint64_t value) { InterlockedMax(texels[at], value); }
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    put(image, id.xy, 7ull << 40 | id.z);
    InterlockedMin(layers[id], image[id.xy]);
    layers[id] = 5;
}
"""


def test_metal_has_the_minimum_and_the_maximum(tmp_path):
    code = _translate(tmp_path, HELPER_SOURCE, ".hlsl", "metal")
    assert "texture2d<ulong, access::read_write> image" in code
    assert "texture2d_array<ulong, access::read_write> layers" in code
    assert "texels.atomic_max(uint2(at), value);" in code
    assert (
        "layers.atomic_min(uint2(id.xy), uint(id.z), image.read(uint2(id.xy)).x);"
        in code
    )
    assert "layers.write(ulong4(5, 0u, 0u, 1u), uint2(id.xy), uint(id.z));" in code


@pytest.mark.parametrize("target", [*TARGETS, "wgsl"])
def test_metal_textures_keep_all_bits(tmp_path, target):
    metal = _translate(tmp_path, WGSL_SOURCE, ".hlsl", "metal")
    # Vulkan's bindings of the buffer and the texture that _results fills.
    metal = metal.replace("[[buffer(0)]]", "[[buffer(1)]]")
    code = _translate(tmp_path, metal, ".metal", target)
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    result = validators.validate(name, code, "compute")
    assert result.accepted, f"{result.log}\n{code}"
    values = _results(tmp_path, _assembly(target, code))
    assert values[:3] == [DEPTH | 3, 13 << 40, 4]


METAL = """#include <metal_stdlib>
using namespace metal;
void put(texture2d<ulong, access::read_write> t, uint2 p, ulong v) { t.atomic_max(p, ulong4(v)); }
kernel void pass(texture2d<ulong, access::read_write> image [[texture(0)]],
                 texture2d_array<ulong, access::read_write> layers [[texture(1)]],
                 texture2d<ulong, access::read> seen [[texture(2)]],
                 texture2d<ulong, access::write> made [[texture(3)]],
                 device ulong* o [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    ulong4 texel = seen.read(id);
    image.atomic_max(id, texel);
    put(image, id, texel.x | 3ul);
    layers.atomic_min(id, 1, ulong4(7ul << 40, 0, 0, 0));
    made.write(image.read(id), id);
    o[0] = layers.read(id, 1).r + made.get_width();
}
"""


@pytest.mark.parametrize("target", [*TARGETS, "wgsl", "metal"])
def test_metal_textures_of_every_access(tmp_path, target):
    code = _translate(tmp_path, METAL, ".metal", target)
    if target == "metal":
        assert "image.atomic_max(uint2(id), texel.x);" in code
        assert "texture2d<ulong, access::read> seen" in code
        return
    name = LANGUAGES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    result = validators.validate(name, code, "compute")
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize(
    "source, suffix, reason",
    [
        (HLSL, ".hlsl", "return nothing, and the result of 'imageAtomicMax'"),
        (
            "RWTexture2D<uint64_t> image;\n[numthreads(1, 1, 1)] void main() "
            "{ InterlockedAdd(image[int2(0, 0)], 1ull); }\n",
            ".hlsl",
            "no 'imageAtomicAdd' for 64-bit texels",
        ),
        (
            "RWTexture2D<int64_t> image;\n[numthreads(1, 1, 1)] void main() "
            "{ InterlockedMax(image[int2(0, 0)], 1ll); }\n",
            ".hlsl",
            "no counterpart of the i64image2D 'image'",
        ),
    ],
    ids=["result", "add", "signed"],
)
def test_metal_refuses_what_it_lacks(tmp_path, source, suffix, reason):
    with pytest.raises(TranslationDiagnostic, match=reason):
        _translate(tmp_path, source, suffix, "metal")
