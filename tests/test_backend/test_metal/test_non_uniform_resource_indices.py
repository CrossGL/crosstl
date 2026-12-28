"""Metal input marks indices into arrays of textures and samplers that may differ between threads.

MSL lets any thread index an ``array<texture2d<float>, N>`` or ``array<sampler, N>`` with any integer. CrossGL,
like HLSL and GLSL, assumes an unmarked resource index is dynamically uniform, so the importer writes
``NonUniformResourceIndex`` around each index whose value is not fixed at compile time.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.non_uniform_resource_indices import is_resource_array_type

PROBE = """#include <metal_stdlib>
using namespace metal;
constant int KC = 1;
kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]],
                  array<texture2d<float>, 2> tex [[texture(0)]],
                  array<sampler, 2> smp [[sampler(0)]]) {
    uint i = id.x;
    int k = int(fin[i]) & 1;
    float local[2] = {fin[i], 1.0};
    float a = tex[k].sample(smp[0], float2(fin[i], 0.5), level(0.0)).x;
    float b = tex[1].sample(smp[0u], float2(fin[i], 0.5), level(0.0)).x;
    float c = tex[KC].read(uint2(k, 0)).x + tex[k + 1 - 1].read(uint2(0, 0)).y;
    outp[i] = a + b + c + local[k];
}
"""

SAMPLE_ONLY = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]],
                  array<texture2d<float>, 2> tex [[texture(0)]], sampler smp [[sampler(0)]]) {
    uint i = id.x;
    int k = int(fin[i]) & 1;
    outp[i] = tex[k].sample(smp, float2(fin[i], 0.5), level(0.0)).x;
}
"""

SAMPLER_INDEX = """#include <metal_stdlib>
using namespace metal;
fragment float4 shade(float4 position [[position]], array<texture2d<float>, 2> tex [[texture(0)]],
                      array<sampler, 2> smp [[sampler(0)]], constant uint& choice [[buffer(0)]]) {
    uint k = uint(position.x) & 1u;
    return tex[0].sample(smp[k], position.xy) + tex[choice].sample(smp[0], position.xy);
}
"""


def _translate(tmp_path, source, backend, name="probe.metal"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def _metal_compiler_available():
    if shutil.which("xcrun") is None:
        return False
    found = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    )
    return found.returncode == 0


@pytest.mark.parametrize(
    "type_name",
    [
        "array<texture2d<float>,2>",
        "array<texture2d<float, access::read>, 4>",
        "const array<depth2d<float>, 3>",
        "array<sampler,2>",
        "metal::array<texture3d<half>, 2>",
        "array_ref<texture2d<float>>",
        "texture2d<float>[2]",
        "constant array<texturecube<float>, 6>&",
    ],
)
def test_resource_array_types(type_name):
    assert is_resource_array_type(type_name)


@pytest.mark.parametrize(
    "type_name",
    [
        "texture2d<float>",
        "texture2d_array<float>",
        "array<float, 4>",
        "array<array<texture2d<float>, 2>, 2>",
        "float[4]",
        "device float*",
        "sampler",
        None,
    ],
)
def test_other_types_are_not_resource_arrays(type_name):
    assert not is_resource_array_type(type_name)


def test_import_marks_indices_that_may_vary(tmp_path):
    crossgl = _translate(tmp_path, PROBE, "cgl")

    assert "tex[NonUniformResourceIndex(k)]" in crossgl
    assert "tex[NonUniformResourceIndex(k + 1 - 1)]" in crossgl
    # Literal and program-scope constant indices select the same element in every thread.
    assert "tex[1]" in crossgl
    assert "tex[KC]" in crossgl
    assert "smp[0]" in crossgl
    assert "smp[0u]" in crossgl
    # Arrays of values are not descriptor arrays.
    assert "local[k]" in crossgl
    assert crossgl.count("NonUniformResourceIndex") == 2


def test_import_marks_sampler_indices_but_not_constant_buffer_values(tmp_path):
    crossgl = _translate(tmp_path, SAMPLER_INDEX, "cgl", "shade.metal")

    assert "smp[NonUniformResourceIndex(k)]" in crossgl
    # Every thread of a draw reads the same ``constant`` address space value, so it is uniform.
    assert "tex[choice]" in crossgl
    assert "tex[0]" in crossgl
    assert crossgl.count("NonUniformResourceIndex") == 1


def test_glsl_keeps_the_non_uniform_qualifier(tmp_path):
    glsl = _translate(tmp_path, PROBE, "opengl")

    assert "#extension GL_EXT_nonuniform_qualifier : require" in glsl
    assert "cgl_nonuniform_tex(int(k), " in glsl
    assert "tex[nonuniformEXT(element)]" in glsl
    assert "tex[1]" in glsl
    if shutil.which("glslangValidator"):
        source = tmp_path / "probe.comp"
        source.write_text(glsl)
        _run(
            ["glslangValidator", "--target-env", "vulkan1.2", str(source)]
            + ["-o", str(tmp_path / "probe.spv")]
        )


def test_spirv_decorates_the_divergent_texture_reads(tmp_path):
    spirv = _translate(tmp_path, PROBE, "vulkan")

    assert "OpCapability ShaderNonUniform" in spirv
    assert re.search(r"OpDecorate %\w+ NonUniform\b", spirv)
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        source = tmp_path / "probe.spvasm"
        source.write_text(spirv)
        binary = tmp_path / "probe.spv"
        _run(["spirv-as", str(source), "-o", str(binary)])
        _run(["spirv-val", str(binary)])


def test_hlsl_spells_the_qualifier_as_non_uniform_resource_index(tmp_path):
    hlsl = _translate(tmp_path, PROBE, "directx")

    assert "tex[NonUniformResourceIndex(k)]" in hlsl
    assert "tex[1]" in hlsl
    entry = re.search(r"\[numthreads\([^)]*\)\]\s*void\s+(\w+)\s*\(", hlsl)
    assert entry is not None
    if shutil.which("dxc"):
        (tmp_path / "probe.hlsl").write_text(hlsl)
        _run(
            ["dxc", "-T", "cs_6_6", "-HV", "2021", "-E", entry.group(1), "probe.hlsl"],
            cwd=tmp_path,
        )


@pytest.mark.parametrize("backend", ["metal", "cuda", "hip", "mojo"])
def test_targets_without_a_qualifier_index_the_array_directly(tmp_path, backend):
    output = _translate(tmp_path, SAMPLE_ONLY, backend)

    assert "NonUniformResourceIndex" not in output
    assert "nonuniformEXT" not in output
    assert re.search(r"tex\[(?:Int\()?k\)?\]", output)
    if backend == "metal" and _metal_compiler_available():
        path = tmp_path / "round_trip.metal"
        path.write_text(output)
        _run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-c",
                str(path),
                "-o",
                str(tmp_path / "round_trip.air"),
            ]
        )
