"""Calls that write their arguments beside operands and in places that evaluate before or after them."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ["vulkan", "directx", "wgsl", "slang", "opengl"]
FUNCTIONS = """
    struct Pair { int k; int m; };
    int up(inout int p) { p = p + 1; return p * 10; }
    int step(inout int p) { p = p + 1; return p; }
    int both(inout int p, int q) { p = p + q; return p; }
    int set(out int p, out uint q) { p = 7; q = 9u; return 5; }
"""


def _values(tmp_path, target, body, count):
    source = (
        "shader main { RWStructuredBuffer<int> o;"
        + FUNCTIONS
        + "compute { layout(local_size_x = 1) in; void main() {"
        + body
        + "} } }"
    )
    values = kernel_values(
        tmp_path, source, target, [("i", [0] * count)], 1, suffix=".cgl"
    )
    return list(values[0])


@pytest.mark.parametrize("target", TARGETS)
def test_operands_before_a_call_have_the_old_values(tmp_path, target):
    body = """
        int v = 3; uvec3 w = uvec3(1u, 2u, 3u);
        ivec4 r = ivec4(v - 1, -v, v, set(v, w.z) << 1);
        o[0] = r.x; o[1] = r.y; o[2] = r.z; o[3] = r.w; o[4] = v + int(w.z);
        Pair s; s.k = 1; s.m = 2; int a[2]; a[0] = 3; a[1] = 4;
        o[5] = s.k + up(s.k); o[6] = s.k * 100 + up(s.k) + s.k; o[7] = max(s.m, up(s.m));
        o[8] = a[0] - both(a[0], a[1]); o[9] = (a[1] + 1) * (a[1] + up(a[1]));
    """
    assert _values(tmp_path, target, body, 10) == [
        *(2, -3, 3, 10, 16),
        *(21, 233, 30, -4, 270),
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_two_calls_in_one_statement_run_in_order(tmp_path, target):
    body = """
        int total = 1; int a[2]; a[0] = 3; a[1] = 4;
        o[0] = both(total, 2) + up(a[0]); o[1] = up(a[0]) + both(total, a[0]);
        o[2] = total;
    """
    assert _values(tmp_path, target, body, 3) == [43, 58, 8]


@pytest.mark.parametrize("target", TARGETS)
def test_a_skipped_call_changes_nothing(tmp_path, target):
    body = """
        Pair s; s.k = 1; s.m = 2; int i = 4;
        o[0] = i > 3 ? s.k + up(s.k) : 7; o[1] = i > 4 ? up(s.k) : s.k;
        o[2] = (i > 3 && s.m + up(s.m) > 3) ? 1 : 2; o[3] = s.m;
        o[4] = (i > 3 || up(s.m) > 3) ? 1 : 2; o[5] = s.m;
        if (i > 4 && up(s.m) > 0) { o[6] = 1; } o[7] = s.m;
    """
    assert _values(tmp_path, target, body, 8) == [21, 2, 1, 3, 1, 3, 0, 3]


@pytest.mark.parametrize("target", TARGETS)
def test_calls_in_the_parts_of_a_loop(tmp_path, target):
    body = """
        int a[2]; a[0] = 0; a[1] = 4; int r = 0;
        for (int k = 0; k < 20; k = k + step(a[0])) { if (k == 3) { continue; } r = r + 1; }
        o[0] = r; o[1] = a[0]; r = 0;
        while (a[1] + up(a[1]) < 100) { r = r + 1; }
        o[2] = r; o[3] = a[1];
        for (int k = 0; k < 9 && k + step(a[1]) < 20; k++) { r = r + 1; }
        o[4] = r; o[5] = a[1];
    """
    assert _values(tmp_path, target, body, 6) == [5, 6, 5, 10, 10, 16]
