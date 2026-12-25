"""Function attributes whose argument is a converted integer constant."""

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
#define LIMIT static_cast<uint32_t>(1024)
[[max_total_threads_per_threadgroup(LIMIT)]]
kernel void k(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = LIMIT; }
"""


def test_a_converted_constant_is_the_argument(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE)
    text = crosstl.translate(str(path), backend="cgl")
    assert "max_total_threads_per_threadgroup(1024)" in text
