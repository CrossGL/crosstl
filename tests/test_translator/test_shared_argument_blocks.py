"""Kernels of one file that take the same arguments share the constant block that holds them.

``third`` and ``fourth`` take another structure than ``first`` and ``second`` in the same buffer. A kernel that is
written to its own module must not declare the block of the others beside its own.
"""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Scales { packed_float3 value; int count; };
struct Shifts { packed_float3 value; int count; };
kernel void first(constant Scales& args [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { out[i] = args.value[0] * args.count; }
kernel void second(constant Scales& args [[buffer(0)]], device float* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) { out[i] = args.value[1] * args.count; }
kernel void third(constant Shifts& args [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { out[i] = args.value[2] + args.count; }
kernel void fourth(constant Shifts& args [[buffer(0)]], device float* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) { out[i] = args.value[1] + args.count; }
"""
NAMES = ["first", "second", "third", "fourth"]
LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "rust": "rust",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_kernel_declares_only_its_own_arguments(tmp_path, target):
    path = tmp_path / "arguments.metal"
    path.write_text(SOURCE, encoding="utf-8")
    codes = crosstl.translate_entries(str(path), target, NAMES, format_output=False)
    assert [*codes] == NAMES
    for name, code in codes.items():
        assert code == crosstl.translate(
            str(path), target, entry_point=name, format_output=False
        )
        assert code.count("args_block") == codes["first"].count("args_block")
        if validators.available(LANGUAGES[target]):
            assert validators.validate(LANGUAGES[target], code).accepted


def test_unselected_arguments_reserve_the_name_for_the_first_binding(tmp_path):
    path = tmp_path / "bindings.metal"
    # Same structure, different binding. Only the parameter attributes distinguish the blocks.
    path.write_text(
        SOURCE.replace(
            "constant Shifts& args [[buffer(0)]]", "constant Scales& args [[buffer(2)]]"
        ),
        encoding="utf-8",
    )
    full = crosstl.translate_entries(str(path), "directx", NAMES, format_output=False)
    selected = ["fourth", "third"]
    subset = crosstl.translate_entries(
        str(path), "directx", selected, format_output=False
    )
    assert list(subset) == selected
    assert "cbuffer args_block : register(b0)" in full["first"]
    for name in selected:
        assert f"cbuffer {name}_args_block : register(b2)" in subset[name]
        assert subset[name] == full[name]
        assert "register(b0)" not in subset[name]
