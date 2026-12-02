"""Slang output of CrossGL texel buffers.

CrossGL ``samplerBuffer`` and ``imageBuffer`` (with the ``i``/``u`` element prefix) are Slang's ``Buffer<T>`` and
``RWBuffer<T>``, which slangc lowers to SPIR-V uniform and storage texel buffers (``OpTypeImage`` with ``Dim``
``Buffer``). Slang output used to copy the GLSL type names into its declarations and refuse ``texelFetch``,
``textureSize``, ``imageLoad``, ``imageStore`` and the image atomics on them.
"""

import os
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused

TEXEL_BUFFERS = """shader TexelBuffers {
    samplerBuffer tex;
    isamplerBuffer itex;
    usamplerBuffer utex;
    imageBuffer img @format(rgba32f);
    iimageBuffer pairs @format(rg32i);
    uimageBuffer counters @format(r32ui);
    imageBuffer plain;
    buffer float* outp;
    float fetch(samplerBuffer t, int i) { return texelFetch(t, i).x; }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = fetch(tex, int(i)) + float(texelFetch(itex, int(i)).y)
                + float(texelFetch(utex, int(i)).y) + float(textureSize(tex)) + float(imageSize(img));
            imageStore(img, int(i), imageLoad(img, int(i)) + vec4(1.0));
            imageStore(pairs, int(i), imageLoad(pairs, int(i)) + ivec4(1));
            uint old = imageAtomicAdd(counters, int(i), 1u);
            uint prev = imageAtomicCompSwap(counters, int(i), 2u, 3u);
            imageStore(plain, int(i), vec4(float(old + prev)));
        }
    }
}
"""


def translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang")


def spirv_of(tmp_path, output, entry="main"):
    """slangc's SPIR-V assembly of ``output``, validated, or ``None`` without slangc and spirv-dis."""
    slangc = shutil.which("slangc")
    disassembler = shutil.which("spirv-dis")
    if slangc is None or disassembler is None:
        return None
    source = tmp_path / "out.slang"
    source.write_text(output)
    binary = tmp_path / "out.spv"
    checked = subprocess.run(
        [slangc, str(source), "-target", "spirv", "-entry", entry, "-stage", "compute"]
        + ["-o", str(binary)],
        capture_output=True,
        text=True,
        env={**os.environ, "SLANG_RUN_SPIRV_VALIDATION": "1"},
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    listed = subprocess.run(
        [disassembler, str(binary)], capture_output=True, text=True, check=True
    )
    return listed.stdout


def test_texel_buffers_declare_slang_buffers(tmp_path):
    output = translate(tmp_path, TEXEL_BUFFERS)
    for declaration in (
        "Buffer<float4> tex : register(t0);",
        "Buffer<int4> itex : register(t1);",
        "Buffer<uint4> utex : register(t2);",
        '[format("rgba32f")] RWBuffer<float4> img : register(u0);',
        '[format("rg32i")] RWBuffer<int2> pairs : register(u1);',
        '[format("r32ui")] RWBuffer<uint> counters : register(u2);',
        "RWBuffer<float4> plain : register(u3);",
        "float fetch(Buffer<float4> t, int i)",
    ):
        assert declaration in output
    for glsl_type in ("samplerBuffer", "imageBuffer"):
        assert f"{glsl_type} " not in output


def test_texel_buffer_operations_are_slang_buffer_operations(tmp_path):
    output = translate(tmp_path, TEXEL_BUFFERS)
    assert "return t.Load(i).x;" in output
    assert "float(itex.Load(int(i)).y)" in output
    assert "tex.GetDimensions(width);" in output
    assert "img[int(i)] = img[int(i)] + float4(1.0);" in output
    # A two-channel texel is widened on load and narrowed on store, as for textures.
    assert "pairs[int(i)] = (int4(pairs[int(i)], 0, 1) + int4(1)).xy;" in output
    assert "InterlockedAdd(counters[int(i)], 1u," in output
    assert "InterlockedCompareExchange(counters[int(i)], 2u, 3u," in output


def test_texel_buffers_are_spirv_texel_buffers(tmp_path):
    listing = spirv_of(tmp_path, translate(tmp_path, TEXEL_BUFFERS))
    if listing is None:
        pytest.skip("slangc and spirv-dis are required")
    assert "OpCapability SampledBuffer" in listing
    assert "OpCapability ImageBuffer" in listing
    images = [
        line.split("=", 1)[1].split()
        for line in listing.splitlines()
        if "OpTypeImage" in line
    ]
    # OpTypeImage <type> <dim> <depth> <arrayed> <ms> <sampled> <format>
    buffer_images = {
        (image[1], image[6], image[7]) for image in images if image[2] == "Buffer"
    }
    assert ("%float", "1", "Unknown") in buffer_images
    assert ("%float", "2", "Rgba32f") in buffer_images
    assert ("%int", "2", "Rg32i") in buffer_images
    assert ("%uint", "2", "R32ui") in buffer_images
    assert ("%float", "2", "Unknown") in buffer_images


def test_cuda_texture_object_fetch_reaches_slang_as_a_texel_buffer(tmp_path):
    # CUDA and HIP import tex1Dfetch on a texture object as texelFetch of a samplerBuffer kernel parameter.
    source = """@compute
fn probe(
    @group(0) @binding(0) var<storage, read_write> fin: array<f32>,
    @group(0) @binding(1) var<storage, read_write> outp: array<f32>,
    samplerBuffer tex
) {
    var i: u32 = gl_GlobalInvocationID.x;
    outp[i] = texelFetch(tex, (i32(fin[i]) & 7)).x;
}
"""
    output = translate(tmp_path, source)
    assert "Buffer<float4> tex" in output
    assert "outp[i] = tex.Load(int(fin[i]) & 7).x;" in output
    listing = spirv_of(tmp_path, output, entry="probe")
    if listing is not None:
        assert "OpCapability SampledBuffer" in listing


@pytest.mark.parametrize(
    "call, reason",
    [
        ("texelFetchOffset(tex, 0, 1)", "a texel buffer has no texel offsets"),
        ("texelFetch(tex, 0.5)", "texel buffer index must be scalar int or uint"),
    ],
)
def test_texel_buffer_fetches_without_a_slang_form_are_refused(tmp_path, call, reason):
    source = f"""shader S {{
    samplerBuffer tex;
    buffer float* outp;
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
            outp[0] = {call}.x;
        }}
    }}
}}
"""
    with pytest.raises(SlangLoweringRefused, match=reason):
        translate(tmp_path, source)


def test_an_unformatted_atomic_texel_buffer_is_refused(tmp_path):
    # RWBuffer<uint4> has no element an Interlocked* function can take; CrossGL names no single-channel format.
    source = """shader S {
    uimageBuffer counters;
    buffer uint* outp;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            outp[0] = imageAtomicAdd(counters, 0, 1u);
        }
    }
}
"""
    with pytest.raises(
        SlangLoweringRefused, match="imageAtomicAdd requires scalar int or uint"
    ):
        translate(tmp_path, source)
