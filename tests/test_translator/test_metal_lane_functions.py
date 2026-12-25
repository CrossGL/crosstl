"""Metal's quad-group and shuffle-and-fill functions in the languages that have none, computed by value."""

import math

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

THREADS = 16
FUNCTIONS = [
    "quad_prefix_inclusive_sum(v)",
    "quad_prefix_exclusive_sum(v)",
    "quad_prefix_inclusive_product(v)",
    "int(quad_prefix_exclusive_product(vec2(1.0, v)).y)",
    "quad_broadcast_first(v)",
    "(quad_is_first() ? 1 : 0)",
    "quad_shuffle_and_fill_up(v, -v, 1u)",
    "quad_shuffle_and_fill_down(v, -v, 3u)",
    "simd_shuffle_and_fill_down(v, -v, 3u)",
    "WaveShuffleAndFillUp(v, -v, 1u)",
    "WaveShuffleAndFillUp(v, -v, 1u, 2u)",
    "simd_shuffle_and_fill_down(v, -v, 1u, 2u)",
    "QuadActiveSum(v)",
]
ACTIVE = FUNCTIONS[:6]
VALUES = [3, 5, 2, 7, 11, 1, 4, 6, 9, 8, 13, 10, 12, 15, 14, 16]


def _kernel(condition, functions):
    writes = "\n".join(
        f"                outp[i * 16u + {place}u] = {function};"
        for place, function in enumerate(functions)
    )
    return f"""shader Lanes {{
    compute {{
        layout(local_size_x = {THREADS}) in;
        buffer int* inp;
        buffer int* outp;
        void main() {{
            uint i = gl_LocalInvocationIndex;
            int v = inp[i];
            outp[i * 16u + 14u] = int(WaveGetLaneCount());
            outp[i * 16u + 15u] = int(WaveGetLaneIndex());
            if ({condition}) {{
{writes}
            }}
        }}
    }}
}}
"""


def _rows(tmp_path, target, condition, functions):
    """The results of each thread, in the order of the threads, one list for each subgroup."""
    source = _kernel(condition, functions)
    _inputs, words = _results(
        tmp_path, target, source, ".cgl", [VALUES, [0] * 16 * THREADS]
    )
    signed = [word - (1 << 32) if word >> 31 else word for word in words]
    rows = [signed[n * 16 : n * 16 + 16] for n in range(THREADS)]
    size = rows[0][14]
    if [row[15] for row in rows] != [n % size for n in range(THREADS)]:
        pytest.skip("the driver does not number the lanes of a subgroup in order")
    return size, rows


def _shifted(values, delta, up):
    filling, size = [-value for value in values], len(values)
    if up:
        return (filling + values)[size - delta : 2 * size - delta]
    return (values + filling)[delta : delta + size]


def _windows(size, delta, up):
    return [
        value
        for first in range(0, THREADS, size)
        for value in _shifted(VALUES[first : first + size], delta, up)
    ]


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_the_values_of_the_lane_functions(tmp_path, target):
    size, rows = _rows(tmp_path, target, "true", FUNCTIONS)
    expected = [
        _windows(4, 1, True),
        _windows(4, 3, False),
        _windows(size, 3, False),
        _windows(size, 1, True),
        _windows(2, 1, True),
        _windows(2, 1, False),
    ]
    for n, row in enumerate(rows):
        quad, place = VALUES[n & ~3 : (n & ~3) + 4], n & 3
        assert row[:6] == [
            sum(quad[: place + 1]),
            sum(quad[:place]),
            math.prod(quad[: place + 1]),
            math.prod(quad[:place]),
            quad[0],
            int(place == 0),
        ]
        assert row[6:12] == [values[n] for values in expected]
        assert row[12] == sum(quad)


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_inactive_lanes_take_no_part(tmp_path, target):
    _size, rows = _rows(tmp_path, target, "(i & 3u) != 0u && i != 5u", ACTIVE)
    for n, row in enumerate(rows):
        active = [m for m in range(n & ~3, (n & ~3) + 4) if m & 3 and m != 5]
        if n not in active:
            assert row[:6] == [0] * 6
            continue
        before = [VALUES[m] for m in active if m < n]
        assert row[:6] == [
            sum(before) + VALUES[n],
            sum(before),
            math.prod(before) * VALUES[n],
            math.prod(before),
            VALUES[active[0]],
            int(n == active[0]),
        ]


@pytest.mark.parametrize(
    "target", ["vulkan", "slang", "wgsl", "directx", "opengl", "cuda", "hip", "rust"]
)
def test_metal_kernels_translate(tmp_path, target):
    calls = [
        function.replace("vec2", "float2").replace(
            "WaveShuffleAndFillUp", "simd_shuffle_and_fill_up"
        )
        for function in FUNCTIONS[:-1]
    ]
    writes = "\n".join(f"  o[i] += {function};" for function in calls)
    path = tmp_path / "lanes.metal"
    path.write_text(f"""#include <metal_stdlib>
using namespace metal;
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]],
              uint size [[threads_per_simdgroup]]) {{
  int v = o[i];
{writes}
  o[i] += int(size);
}}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "quad_prefix_inclusive_sum(" not in code
    if target == "wgsl":
        # One name for the subgroup size, the parameter's.
        assert code.count("subgroup_size") == 1


def test_metal_keeps_the_functions(tmp_path):
    path = tmp_path / "lanes.cgl"
    path.write_text(_kernel("true", FUNCTIONS))
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "crossgl_quad" not in code and "quad_prefix_inclusive_sum(v)" in code


def test_metal_casts_the_results_of_the_functions(tmp_path):
    """PyTorch shifts 64-bit values as two integers: the shift returns the type of its first argument."""
    path = tmp_path / "scan.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void scan(device long* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    long value = data[i];
    const auto fill = as_type<int2>(numeric_limits<long>::max());
    value += as_type<long>(simd_shuffle_and_fill_down(as_type<int2>(value), fill, 1));
    auto pair = quad_shuffle_and_fill_up(as_type<int2>(value), fill, 1);
    data[i] = as_type<long>(pair);
}
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "as_type<int64_t>(simd_shuffle_and_fill_down(as_type<int2>(value)" in code
    assert "int2 pair = quad_shuffle_and_fill_up(" in code
