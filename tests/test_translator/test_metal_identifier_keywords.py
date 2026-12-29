"""Metal programs whose names are keywords of CrossGL or of the target."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_KERNEL = """
#include <metal_stdlib>
using namespace metal;
constant float vector = 3.0f;
struct Pair {{ float {name}; uchar4 b; }};
float defer(float typealias) {{ return typealias + vector; }}
kernel void f(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    float4 {name} = float4(i);
    {name}.x += 2.0f;
    uchar4 bytes = uchar4(i + 1);
    Pair pair;
    pair.{name} = {name}.x;
    pair.b = bytes;
    o[i] = defer(pair.{name}) + max({name}, 1.0f).y + float(pair.b.z);
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", ["let", "match", "no_diff", "functype", "spirv_asm"])
def test_values_of_programs_with_such_names(tmp_path, target, name):
    values = kernel_values(
        tmp_path, _KERNEL.format(name=name), target, [("f", [0.0] * 3)], 3
    )
    assert values[0] == [i + 2.0 + 3.0 + max(i, 1.0) + i + 1.0 for i in range(3)]
