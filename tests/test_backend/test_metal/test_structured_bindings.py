"""``auto [a, b] = value;`` of C++17, which Metal 4 has."""

import pytest

import crosstl
from crosstl.backend.Metal.structured_bindings import MetalStructuredBindingError
from tests.kernel_value_helpers import kernel_values
from tests.metal_case_helpers import CASE_TARGETS, case_kernel, check_cases

DECLARATIONS = """
struct Pair { float a; int b; };
Pair make(float x) { return {x, 2}; }
thread Pair& selected(thread Pair& value) { return value; }
struct Nested { float3 v; float w[2]; Pair p; };
array<float, 2> two() { return {3, 4}; }
struct Maker { Pair get() const { return {4, 5}; } };
template <typename A, typename B> struct Two { A first; B second; };
template <typename A, typename B> Two<A, B> both(A a, B b) { return {a, b}; }
template <typename T> float product(T v) { auto [f, s] = both(v, 2); return f * s; }
"""
CASES = {
    "the result of a call": ("auto [a, b] = make(3); o[0] = a * b;", [6]),
    "a copy": (
        "Pair p{1, 2}; auto [a, b] = p; p.a = 9; a += 1; o[0] = a; o[1] = p.a; o[2] = b;",
        [2, 9, 2],
    ),
    "a copy of a returned reference": (
        "Pair p{1, 2}; auto [x, y] = selected(p); p.a = 7; o[0] = x; o[1] = y; o[2] = p.a;",
        [1, 2, 7],
    ),
    "a thread reference": (
        "Pair p{1, 2}; thread auto& [a, b] = p; a += 4; b *= 3; o[0] = p.a; o[1] = p.b;",
        [5, 6],
    ),
    "a reference": (
        "Pair p{1, 2}; auto& [a, b] = p; a += 4; b *= 3; o[0] = p.a; o[1] = p.b;",
        [5, 6],
    ),
    "constants": (
        "const auto [a, b] = make(5); const auto& [c, d] = make(6); o[0] = a + b + c + d;",
        [15],
    ),
    "a copy of an array": (
        "float v[3] = {1, 2, 3}; auto [x, y, z] = v; v[0] = 9; o[0] = x + 10 * y + 100 * z;",
        [321],
    ),
    "a reference to an array": (
        "float v[2] = {1, 2}; thread auto& [x, y] = v; x = 7; o[0] = v[0] + y;",
        [9],
    ),
    "a library array": ("auto [x, y] = two(); o[0] = x * y;", [12]),
    "vectors": (
        "auto [x, y] = float2(3, 5); float3 q(1, 2, 3); auto [r, s, t] = q; o[0] = x * y + r + s + t;",
        [21],
    ),
    "members that are arrays and structures": (
        "Nested q; q.v = float3(1, 2, 3); q.w[0] = 4; q.w[1] = 5; q.p = {6, 7};"
        " auto [v, w, p] = q; auto [l, m] = w; auto [pa, pb] = p; o[0] = v.z + l * m + pa * pb;",
        [65],
    ),
    "a loop over an array": (
        "Pair ps[3] = {{1, 2}, {3, 4}, {5, 6}}; float s = 0; for (auto [a, b] : ps) s += a * b;"
        " for (thread auto& [a, b] : ps) a += 1; o[0] = s; o[1] = ps[2].a;",
        [44, 6],
    ),
    "the header of a loop": (
        "float s = 0; for (auto [a, b] = make(0); a < 4; a += b) s += a; o[0] = s;",
        [2],
    ),
    "the header of a condition": (
        "if (auto [a, b] = make(3); a > b) o[0] = a; else o[0] = b;",
        [3],
    ),
    "a template with several types": ("o[0] = product(1.5f) + product(4);", [11]),
    "a value that is computed once": (
        "Pair ps[2] = {{1, 2}, {3, 4}}; int i = 0; auto [a, b] = ps[i++]; auto [c, d] = ps[i];"
        " o[0] = a * b + c * d; o[1] = i;",
        [14, 1],
    ),
    "a reference to the chosen element": (
        "Pair ps[2] = {{1, 2}, {3, 4}}; uint i = 0; thread auto& [x, y] = ps[i++];"
        " x += 7; y += 11; o[0] = ps[0].a; o[1] = ps[0].b; o[2] = ps[1].a; o[3] = i;",
        [8, 13, 3, 1],
    ),
    "a const reference sees later stores": (
        "Pair ps[2] = {{1, 2}, {3, 4}}; int i = 0; const thread auto& [x, y] = ps[i + 1];"
        " i = -1; ps[1].a = 7; ps[1].b = 13; o[0] = x; o[1] = y;",
        [7, 13],
    ),
    "subscripts evaluated in order": (
        "int ps[2][2][2] = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}; int i = 0; int bound_0 = 2;"
        " thread auto& [x, y] = ps[i++][i++]; x = 11; y = 13;"
        " o[0] = ps[0][1][0]; o[1] = ps[0][1][1]; o[2] = i; o[3] = bound_0;",
        [11, 13, 2, 2],
    ),
    "braces and parentheses": (
        "auto [a, b]{make(3)}; auto [c, d](make(4)); o[0] = a * b + c * d;",
        [14],
    ),
    "the result of a member function": (
        "Maker m; auto [a, b] = m.get(); o[0] = a * b;",
        [20],
    ),
}


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_names_stand_for_the_parts_of_a_value(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)


@pytest.mark.parametrize(
    "body",
    ["auto [a] = make(3);", "auto [a, b, c] = make(3);", "auto [a, b] = float3(1);"],
)
def test_as_many_names_as_parts(tmp_path, body):
    path = tmp_path / "kernel.metal"
    path.write_text(case_kernel(DECLARATIONS, {"names": (body + " o[0] = a;", [0])}))
    with pytest.raises(MetalStructuredBindingError):
        crosstl.translate(str(path), backend="opengl")


@pytest.mark.parametrize("qualifier", ["thread", "const thread"])
def test_reference_return_is_not_an_independent_copy(tmp_path, qualifier):
    body = (
        "Pair p{1, 2}; " + qualifier + " auto& [x, y] = selected(p);"
        " p.a = 7; o[0] = x + y;"
    )
    path = tmp_path / "kernel.metal"
    path.write_text(case_kernel(DECLARATIONS, {"alias": (body, [9])}))
    with pytest.raises(MetalStructuredBindingError, match="return a reference"):
        crosstl.translate(str(path), backend="vulkan")


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_device_structured_references_alias_the_buffer(tmp_path, target):
    source = """#include <metal_stdlib>
    using namespace metal;
    struct Pair { int a; int b; };
    kernel void run(device Pair* pairs [[buffer(0)]]) {
        uint i = 0;
        device auto& [x, y] = pairs[i++];
        const device auto& [left, right] = pairs[0];
        x += 7;
        y += 11;
        pairs[1].a = left + right;
        pairs[1].b = i;
    }
    """
    buffers = [("i", [1, 2, 3, 4, -91, 17])]
    assert kernel_values(tmp_path, source, target, buffers, 1) == [
        [8, 13, 21, 1, -91, 17]
    ]
