"""Metal templates that name a member type of another template, and overloads that such types choose."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

FRAGMENT = """#include <metal_stdlib>
using namespace metal;
template <typename T, int R>
struct Fragment {
    typedef vec<T, 2> small;
    typedef vec<T, 3> large;
    static void fill(thread small& to, thread small& from) {
        large wide, held;
        held = large(from.x, from.y, 1);
        fill(wide, held);
        to = small(wide.y, wide.z);
    }
    static void fill(thread large& to, thread large& from) { to = from * T(R); }
};
"""
KERNEL = """kernel void run(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
{body}
}}
"""
# Name -> (what stands before the kernel, the body of the kernel, the values it writes).
KERNELS = {
    "overloads of a named vector": (
        "",
        """    float2 a, b = float2(3, 4);
    Fragment<float, 8>::fill(a, b);
    out[0] = a.x; out[1] = a.y;""",
        [32.0, 8.0],
    ),
    "members of a dependent type": (
        """template <typename T, int N> struct Tile {
    typedef Fragment<T, 8> Frag;
    typename Frag::small parts[N];
};
template <typename T> struct Pair { Tile<T, 3> first, second; };
template <typename T> void twice(thread Tile<T, 3>& tile) { tile.parts[1] = tile.parts[1] * T(2); }
""",
        """    Pair<float> pair;
    pair.second.parts[0] = float2(3, 4);
    Fragment<float, 8>::fill(pair.second.parts[1], pair.second.parts[0]);
    twice(pair.second);
    out[0] = pair.second.parts[1].x; out[1] = pair.second.parts[1].y;""",
        [64.0, 16.0],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", KERNELS)
def test_a_member_type_of_a_template_is_the_type_it_names(tmp_path, target, name):
    before, body, expected = KERNELS[name]
    source = FRAGMENT + before + KERNEL.format(body=body)
    assert kernel_values(tmp_path, source, target, [("f", [0.0] * 2)], 1)[0] == expected
