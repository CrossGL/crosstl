"""The values of a brace list are converted to the 8- and 16-bit integers that they initialize."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CROSSGL = """
shader Lists {
    struct Part { int8 a; uint16 b[2]; int n; float f; };
    const int8 TABLE[3] = {200, 5, -129};
    compute {
        layout(local_size_x = 1) in;
        void main(RWStructuredBuffer<int> o @buffer(0), uvec3 g @gl_WorkGroupID) {
            uint i = g.x;
            int x = o[0];
            int8 a[2] = {x, x + 1};
            Part p = {200, {70000, x}, 300, 1.5};
            int8 n[2][2] = {{x, 1}, {2, 300}};
            uint8 u[2] = {-1, 300};
            int16 s[2];
            s = {40000, x * 200};
            o[0] = int(a[i]) * 1000 + int(a[i + 1]);
            o[1] = int(p.a);
            o[2] = int(p.b[i]) + int(p.b[i + 1]) * 10000;
            o[3] = p.n + int(p.f * 2.0);
            o[4] = int(n[i][0]) * 1000 + int(n[i + 1][1]);
            o[5] = int(u[i]) * 1000 + int(u[i + 1]);
            o[6] = int(s[i]);
            o[7] = int(s[i + 1]);
            o[8] = int(TABLE[i]) * 1000 + int(TABLE[i + 2]);
        }
    }
}
"""
OPENCL = """
__kernel void k(__global int* o) {
    int x = o[0], i = get_group_id(0);
    char a[2] = {x, x + 1};
    uchar u[2] = {x * 3, 300};
    o[0] = a[i] * 1000 + a[i + 1];
    o[1] = u[i] * 1000 + u[i + 1];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_of_crossgl_lists(tmp_path, target):
    buffers = [("i", [200] + [0] * 8)]
    values = kernel_values(tmp_path, CROSSGL, target, buffers, 1, suffix=".cgl")[0]
    assert values == [
        *(-56055, -56, 2004464, 303, -55956, 255044),
        *(-25536, -25536, -56000 + 127),
    ]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_of_opencl_lists(tmp_path, target):
    buffers = [("i", [200, 0])]
    values = kernel_values(tmp_path, OPENCL, target, buffers, 1, suffix=".cl")[0]
    assert values == [-56055, 88044]


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "directx", "opengl"])
def test_only_values_that_may_not_fit_are_converted(tmp_path, target):
    path = tmp_path / "lists.cgl"
    path.write_text("""
shader Lists {
    compute {
        layout(local_size_x = 1) in;
        void main(RWStructuredBuffer<int> o @buffer(0), uvec3 g @gl_WorkGroupID) {
            int8 a[3] = {127, 0, 5};
            int b[2] = {200, 70000};
            o[0] = int(a[g.x]) + b[g.x];
        }
    }
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"[{(]127, 0, 5[})]", code), code
    assert re.search(r"[{(]200, 70000[})]", code), code
