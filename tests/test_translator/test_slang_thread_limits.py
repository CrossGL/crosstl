"""Metal's limit on the threads of a pipeline, a hint Slang has no spelling for."""

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(64)]] kernel void run(device uint* o [[buffer(0)]],
                                                          uint i [[thread_position_in_grid]]) { o[i] = i; }
"""


def test_slang_output_leaves_the_thread_limit_out(tmp_path):
    path = tmp_path / "limit.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    assert "max_total_threads" not in code and "numthreads(" in code
