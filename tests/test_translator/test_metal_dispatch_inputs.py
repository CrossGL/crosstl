"""Metal kernel inputs that describe the dispatch, and tile memory, in output for other languages."""

import pytest

import crosstl
from crosstl.translator.semantics.metal_dispatch_inputs import (
    MetalDispatchInputUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values

from .test_memory_views import _results

VALUES = """
#include <metal_stdlib>
using namespace metal;
kernel void k(ushort2 grid [[threads_per_grid]], uint3 group [[dispatch_threads_per_threadgroup]],
              uint quads [[quadgroups_per_threadgroup]], uint index [[thread_index_in_threadgroup]],
              device uint* outp [[buffer(0)]]) {
    if (index == 0) { outp[0] = grid.x + grid.y; outp[1] = group.x + group.z; outp[2] = quads; }
}
"""

KERNEL = """
#include <metal_stdlib>
using namespace metal;
kernel void k(uint2 value [[%s]], device uint* outp [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    outp[i] = value.x;
}
"""

TILE = """
#include <metal_stdlib>
using namespace metal;
struct Tile { atomic_int lights; };
fragment float4 fs(float4 p [[position]], threadgroup Tile* tile [[threadgroup(0)]]) {
    return p * atomic_load_explicit(&tile->lights, memory_order_relaxed);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "slang", "directx", "opengl"))
def test_the_dispatch_describes_itself(tmp_path, target):
    if target == "directx":
        # Direct3D gets the group count from the host in CrossGLDispatchInfo.
        # Bind the padded uint3 as a uniform buffer at its reflected binding.
        groups = [1, 1, 1, 0]
        outp, counts = kernel_values(
            tmp_path, VALUES, target, [("I", [9, 9, 9]), ("I", groups)], 1
        )
        assert counts == groups
    else:
        (outp,) = _results(tmp_path, target, VALUES, ".metal", [[9, 9, 9]])
    assert outp == [2, 2, 1]


@pytest.mark.parametrize("target", ("cuda", "hip", "mojo"))
@pytest.mark.parametrize("name", ("threads_per_grid", "threads_per_threadgroup"))
def test_no_dispatch_size_is_a_kernel_argument(tmp_path, target, name):
    code = _translate(tmp_path, KERNEL % name, target)
    entry = next(
        line
        for line in code.splitlines()
        if "void k(" in line or line.startswith("def k(") or "fn k(" in line
    )
    assert "value" not in entry


@pytest.mark.parametrize("target", ("wgsl", "slang", "vulkan", "directx", "cuda"))
def test_a_stage_in_region_is_refused(tmp_path, target):
    with pytest.raises(MetalDispatchInputUnsupportedError, match="stage-in region"):
        _translate(tmp_path, KERNEL % "grid_origin", target)


@pytest.mark.parametrize("target", ("wgsl", "slang", "vulkan", "directx", "opengl"))
def test_tile_memory_of_a_fragment_function_is_refused(tmp_path, target):
    with pytest.raises(
        MetalDispatchInputUnsupportedError,
        match=r"has no form of\. Move the tile data into a buffer written by an earlier pass",
    ):
        _translate(tmp_path, TILE, target)
