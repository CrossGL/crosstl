"""Level-0 reads through a sampler that the source fixes become texel fetches."""

import itertools

import pytest

import crosstl
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
STATES = [
    f"CLK_NORMALIZED_COORDS_{normalized} | CLK_ADDRESS_{address} | CLK_FILTER_{chosen}"
    for normalized, address, chosen in itertools.product(
        ["FALSE", "TRUE"], ["CLAMP", "CLAMP_TO_EDGE"], ["NEAREST", "LINEAR"]
    )
] + [
    f"CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_{address} | CLK_FILTER_LINEAR"
    for address in ("REPEAT", "MIRRORED_REPEAT")
]


def translate(tmp_path, state, target):
    path = tmp_path / "fixed.cl"
    path.write_text(
        f"constant sampler_t s = {state};\n"
        "kernel void k(read_only image2d_t i, global float4* o) {\n"
        "    float2 p = (float2)((float)get_global_id(0), 1.5f);\n"
        "    o[0] = read_imagef(i, s, p);\n}\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "wgsl"])
@pytest.mark.parametrize("state", STATES)
def test_output_compiles(tmp_path, state, target):
    generated = translate(tmp_path, state, target)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("filtering,fetches", [("NEAREST", 1), ("LINEAR", 4)])
def test_a_filter_reads_its_texels(tmp_path, filtering, fetches):
    code = translate(
        tmp_path,
        f"CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_{filtering}",
        "opengl",
    )
    assert code.count("texelFetch(") == fetches
