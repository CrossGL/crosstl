"""Slots that hold for Vulkan alone: ``[[vk::binding]]`` in HLSL, and the order of a Slang module's parameters.

The expected slots are those slangc 2026.20 and DXC 1.9 write for the sources themselves. ``test_slangc_agrees`` reads
them from slangc where it is installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.spirv_friendly_names import translate_spirv

ENTRY = """
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    outp[id.x] = t.SampleLevel(s, float2(0.5, 0.5), 0).x * scale * inp[id.x];
}
"""
# The names in the order of the declarations, with the slot of each.
IN_ORDER = {"t": 0, "s": 1, "Params": 2, "outp": 3, "inp": 4}
SLANG = """
Texture2D<float4> t;
SamplerState s;
cbuffer Params { float scale; };
RWStructuredBuffer<float> outp;
StructuredBuffer<float> inp;
[shader("compute")]""" + ENTRY
HLSL = """
[[vk::binding(4, 1)]] Texture2D<float4> t : register(t0);
[[vk::binding(3, 1)]] SamplerState s : register(s0);
[[vk::binding(2)]] cbuffer Params : register(b0) { float scale; };
[[vk::binding(1)]] RWStructuredBuffer<float> outp : register(u0);
[[vk::binding(7)]] StructuredBuffer<float> inp : register(t1, space2);
""" + ENTRY
HLSL_SLOTS = {"t": (1, 4), "s": (1, 3), "Params": (0, 2), "outp": (0, 1), "inp": (0, 7)}
TARGETS = ["vulkan", "wgsl", "rust", "slang"]


def translate(tmp_path, source, target, suffix="slang"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source, encoding="utf-8")
    if target == "vulkan":
        return translate_spirv(str(path))
    return crosstl.translate(str(path), backend=target, format_output=False)


def slots(code, target):
    """``{name: (set, binding)}`` of the resources in ``code``."""
    if target == "vulkan":
        found = {}
        for name, kind, number in re.findall(
            r"OpDecorate %(\w+) (DescriptorSet|Binding) (\d+)", code
        ):
            found.setdefault(name, {})[kind] = int(number)
        return {
            re.sub(r"_\d+$", "", name): (slot["DescriptorSet"], slot["Binding"])
            for name, slot in found.items()
        }
    pattern = {
        "wgsl": r"@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<[^>]*>)? _?(\w+)",
        "rust": r"descriptor_set = (\d+), binding = (\d+)\)\]\s*(\w+)",
        "slang": r"vk::binding\((\d+), (\d+)\)\]\] (?:cbuffer|[\w<>]+) (\w+)",
    }[target]
    found = {}
    for first, second, name in re.findall(pattern, code):
        pair = (int(first), int(second))
        name = "Params" if name == "params" else name
        found[name] = pair[::-1] if target == "slang" else pair
    return found


@pytest.mark.parametrize("target", TARGETS)
def test_slang_parameters_are_bound_in_order(tmp_path, target):
    found = slots(translate(tmp_path, SLANG, target), target)
    assert found == {name: (0, binding) for name, binding in IN_ORDER.items()}


@pytest.mark.parametrize("target", TARGETS)
def test_hlsl_vulkan_bindings_are_kept(tmp_path, target):
    code = translate(tmp_path, HLSL, target, "hlsl")
    assert slots(code, target) == HLSL_SLOTS


def test_other_numberings_do_not_change(tmp_path):
    """The Vulkan slots do not move Direct3D registers and Metal argument table entries."""
    hlsl = translate(tmp_path, SLANG, "directx")
    assert "Texture2D t : register(t0);" in hlsl
    assert "SamplerState s : register(s0);" in hlsl
    metal = translate(tmp_path, SLANG, "metal")
    assert re.search(r"\bt \[\[texture\(0\)\]\]", metal)
    assert re.search(r"\bs \[\[sampler\(0\)\]\]", metal)
    slang = translate(tmp_path, HLSL, "slang", "hlsl")
    for text in ("t : register(t0)", "s : register(s0)", "Params : register(b0)"):
        assert text in slang


def test_arrays_take_one_binding_and_counted_buffers_two(tmp_path):
    source = """
AppendStructuredBuffer<float> outp;
Texture2D<float4> t[2][3];
cbuffer Params { float scale; };
groupshared float shared_value;
static const float half_value = 0.5;
SamplerState s;
"""
    crossgl = translate(tmp_path, source, "cgl")
    found = re.findall(r"(\w+)[\[\]\d]* @vk_binding\((\d+), 0\)", crossgl)
    assert dict(found) == {"outp": "0", "t": "2", "Params": "3", "s": "4"}


@pytest.mark.parametrize(
    "first",
    [
        "[[vk::binding(3)]] SamplerState s;",
        "SamplerState s : register(s3);",
        "import other;",
    ],
)
def test_modules_with_other_binding_rules_are_left_alone(tmp_path, first):
    source = first + "\nTexture2D<float4> t;\ncbuffer Params { float scale; };\n"
    assert "vk_binding" not in translate(tmp_path, source, "cgl")


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (
            "uniform float loose;",
            {"GlobalParams": (0, 0), "t": (1, 0), "Params": (2, 0)},
        ),
        (
            "struct Pair { Texture2D a; SamplerState b; }; Pair pair;",
            {"pair_a": (0, 0), "pair_b": (1, 0), "t": (2, 0), "Params": (3, 0)},
        ),
        (
            "struct Pair { float a; }; ParameterBlock<Pair> pair;",
            {"pair": (0, 1), "t": (0, 0), "Params": (1, 0)},
        ),
    ],
)
def test_loose_uniforms_and_structures_take_slangcs_slots(tmp_path, first, expected):
    source = first + "\nTexture2D<float4> t;\ncbuffer Params { float scale; };\n"
    crossgl = translate(tmp_path, source, "cgl")
    found = re.findall(r"(\w+) @vk_binding\((\d+), (\d+)\)", crossgl)
    assert {name: (int(n), int(group)) for name, n, group in found} == expected


def test_a_shared_slot_is_left_to_the_generators(tmp_path):
    """WGSL has no combined image sampler, which DXC makes of a texture and a sampler in one slot."""
    source = HLSL.replace("vk::binding(3, 1)", "vk::binding(4, 1)")
    found = slots(translate(tmp_path, source, "wgsl", "hlsl"), "wgsl")
    assert len(set(found.values())) == len(found) == 5


def test_slangc_agrees(tmp_path):
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    (tmp_path / "source.slang").write_text(SLANG, encoding="utf-8")
    done = subprocess.run(
        [slangc, "source.slang", "-target", "spirv-asm"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    found = {
        name.split("_")[0]: int(number)
        for name, number in re.findall(r"OpDecorate %(\w+) Binding (\d+)", done.stdout)
    }
    assert found == IN_ORDER
