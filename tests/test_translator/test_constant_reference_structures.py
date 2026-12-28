"""A Metal kernel's ``constant T&`` keeps the bytes of ``T`` in CUDA, HIP, Rust and Mojo output."""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Light { float3 direction; float bands; float4 tint; };
struct Ray { float2 at; float3 along; };
struct Pair { float first; float2 second; };
struct Tight { packed_float3 a; float b; };
struct Outer { float w[3]; Pair pair; Light light; };
float use(constant Pair& pair) { return pair.second.y; }
float shadow(float light) { return light; }
kernel void k(device float* out [[buffer(0)]], constant Light& light [[buffer(1)]], constant Ray& ray [[buffer(2)]],
              constant Pair& pair [[buffer(3)]], constant Tight& tight [[buffer(4)]],
              constant Outer& outer [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  float s = light.bands + light.tint.w + ray.along.x + use(pair) + tight.b + tight.a.z;
  s += outer.w[i % 3] + outer.pair.second.x + outer.light.bands;
  { float light = s; s += shadow(light); }
  Light copy = light;
  out[i] = s + copy.bands;
}
"""


def _translate(tmp_path, target, source=KERNEL):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _accepted(target, code):
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_misplaced_members_are_read_from_words(tmp_path, target):
    code = _translate(tmp_path, target)
    signature = re.search(r"void k\(([^)]*)\)", code)[1]
    for name in ("light_buffer", "ray", "outer"):
        assert re.search(rf"const (uint|unsigned int) ?\* ?{name}\b", signature)
    # The members of these are where a C structure puts them.
    assert re.search(r"const Pair ?& ?pair\b", signature)
    # ``light.bands`` is at byte 16 of 32-bit words, and ``ray.along`` at byte 16 of ``ray``.
    folded = re.sub(r"\((?:uint|static_cast<unsigned int>)\(0\) \* \d+u\) \+ ", "", code)  # fmt: skip
    assert "light_buffer[(4u)]" in folded
    assert "ray[(4u)]" in folded
    _accepted(target, code)


def test_rust_structures_are_padded(tmp_path):
    # A Vulkan uniform block holds arrays and structures at multiples of 16 bytes, which MSL does not.
    with pytest.raises(ValueError, match="multiples of 16 bytes"):
        _translate(tmp_path, "rust")
    source = KERNEL.replace(
        "constant Outer& outer [[buffer(5)]], uint", "uint"
    ).replace("  s += outer.w[i % 3] + outer.pair.second.x + outer.light.bands;\n", "")
    code = _translate(tmp_path, "rust", source)
    held = re.search(r"pub struct Light_metal \{(.*?)\}", code, re.S)[1]
    assert re.findall(r"pub (\w+):", held)[:3] == ["direction", "_pad0", "bands"]
    held = re.search(r"pub struct Ray_\w+ \{(.*?)\}", code, re.S)[1]
    assert re.findall(r"pub (\w+):", held)[:4] == ["at", "_pad0", "_pad1", "along"]
    _accepted("rust", code)


def test_mojo_vectors_have_the_same_places(tmp_path):
    _accepted("mojo", _translate(tmp_path, "mojo"))


def test_only_cuda_reads_the_mark_of_a_structure_it_alone_moves(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Frame { float3x3 turn; };
kernel void k(device float* out [[buffer(0)]], constant Frame& frame [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  out[i] = frame.turn[1].x;
}
"""
    code = _translate(tmp_path, "cuda", source)
    assert "const uint* frame" in code
    _accepted("cuda", code)
    assert "@host_layout(metal)" in _translate(tmp_path, "cgl", source)
    for target in ("wgsl", "metal", "directx"):
        assert "host_layout" not in _translate(tmp_path, target, source)


ARRAYS = """#include <metal_stdlib>
using namespace metal;
struct Light { float3 direction; float power; };
struct Tight { packed_float3 at; float power; };
kernel void k(LIGHTS [[buffer(0)]], TIGHT [[buffer(1)]], device float* out [[buffer(2)]],
              uint i [[threadgroup_position_in_grid]]) {
  out[i] = lights[i].direction.y + 10 * lights[i].power + 100 * tight[i].at.z + 1000 * tight[i].power;
}
"""


@pytest.mark.parametrize(
    "lights,tight",
    (
        ("constant array<Light, 2>& lights", "constant array<Tight, 2>& tight"),
        ("constant Light (&lights)[2]", "constant Tight (&tight)[2]"),
    ),
    ids=("array", "reference"),
)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_array_of_structures(tmp_path, target, lights, tight):
    source = ARRAYS.replace("LIGHTS", lights).replace("TIGHT", tight)
    # A float3 of MSL takes 16 bytes, and a structure that holds one a multiple of them.
    buffers = [
        ("f", [0, 1, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0]),
        ("f", [0, 0, 5, 6, 0, 0, 7, 8]),
        ("f", [0, 0]),
    ]
    result = kernel_values(tmp_path, source, target, buffers, 2, ".metal")
    assert result[-1] == [1 + 20 + 500 + 6000, 3 + 40 + 700 + 8000]
