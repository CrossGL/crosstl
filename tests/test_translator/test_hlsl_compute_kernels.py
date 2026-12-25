"""Metal kernels whose HLSL output DXC rejected or the translator refused, reduced from llama.cpp's."""

import pytest

import crosstl
from tests.test_translator.test_directx_float_atomics import _compile

HOST = "".join(f"#define CROSSGL_WORKGROUP_SIZE_{axis} 8\n" for axis in "XYZ")

CONSTANT_ATOMICS = """
kernel void run(device atomic_uint* counts [[buffer(0)]], device uint* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    const uint before = atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);
    const uint now = i > 4u ? atomic_load_explicit(&counts[1], memory_order_relaxed) : 0u;
    out[i] = before + now;
}
"""

# HLSL reads First's words from registers, since it cannot place an array of int as Metal does.
BLOCKS_OF_ONE_NAME = """
struct First { float scale; int offsets[3]; };
struct Second { int count; float scale; };
kernel void first(constant First& args [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = float(args.offsets[i % 3u]) * args.scale;
}
kernel void second(constant Second& args [[buffer(0)]], device float* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    out[i] = float(args.count) * args.scale;
}
"""

NAMESPACE_NAME = """
kernel void run(device float* dx [[buffer(0)]], device const float* dy [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    dx[i] = dy[i] * 2.0f;
}
"""

INDEXED_VECTOR_IN_WIDE_SUM = """
struct Args { ulong start; int step; };
kernel void run(constant Args& args [[buffer(0)]], device float* out [[buffer(1)]],
                uint3 size [[threads_per_threadgroup]], uint i [[thread_position_in_grid]]) {
    ulong offset = args.start;
    offset += size[0] * args.step;
    out[offset] = float(i);
}
"""


def _hlsl(tmp_path, kernels):
    source = tmp_path / "kernels.metal"
    source.write_text(f"#include <metal_stdlib>\nusing namespace metal;\n{kernels}")
    hlsl = crosstl.translate(source, "directx", format_output=False)
    _compile(HOST + hlsl, tmp_path, profile="cs_6_2")
    return hlsl


def test_constant_results_of_atomics_are_written_after_their_declaration(tmp_path):
    hlsl = _hlsl(tmp_path, CONSTANT_ATOMICS)

    assert "    uint before;" in hlsl
    assert "    uint now;" in hlsl


def test_a_block_read_from_registers_leaves_its_name_to_another_kernel(tmp_path):
    hlsl = _hlsl(tmp_path, BLOCKS_OF_ONE_NAME)

    assert "ConstantBuffer<Second> args : register(b1);" in hlsl
    assert "static First first_args;" in hlsl


def test_a_resource_named_as_the_dx_namespace_is_renamed(tmp_path):
    assert "RWStructuredBuffer<float> dx_ : register(u0);" in _hlsl(
        tmp_path, NAMESPACE_NAME
    )


def test_a_function_that_writes_nothing_may_feed_a_wide_compound_assignment(tmp_path):
    _hlsl(tmp_path, INDEXED_VECTOR_IN_WIDE_SUM)


@pytest.mark.parametrize("name", ["dx", "line"])
def test_a_local_of_a_scoped_name(tmp_path, name):
    hlsl = _hlsl(
        tmp_path,
        NAMESPACE_NAME.replace(
            "dx[i] =", f"float {name} = 1.0f; out[i] = {name} *"
        ).replace("dx [[", "out [["),
    )

    assert (f"float {name} = 1.0" in hlsl) == (name == "dx")
