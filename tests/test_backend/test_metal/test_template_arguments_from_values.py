"""Metal template arguments deduced from typedef'd types and from members of structures."""

import pytest

import crosstl
from crosstl.backend.Metal.number_typedefs import expand_number_typedefs
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef float R;
typedef float2 V;
using T = ushort;
typedef long L;
struct P { R r; V v; int2 i; };
template <typename U> U twice(U x) { return x + x; }
template <typename U> U larger(U x, U y) { return x > y ? x : y; }
P made(R r) { P p; p.r = r; p.v = V(r, r + 1); p.i = int2(r); return p; }
kernel void k(device float* f [[buffer(0)]], device int* o [[buffer(1)]], device const T* u [[buffer(2)]]) {
    R r = f[0];
    V v = V(r, 2);
    T A = u[0];
    L l = 6;
    P p = {r, v, int2(4, 5)};
    P ps[2] = {p, p};
%s
}
"""
REALS = {
    "twice(r * 2)": 6,
    "twice(-r)": -3,
    "twice(R(r))": 3,
    "twice(r > 1 ? r : R(0))": 3,
    "larger(r, R(3))": 3,
    "twice(v * 2).y": 8,
    "twice(V(r)).x": 3,
    "twice(p.r)": 3,
    "twice(p.r * r)": 4.5,
    "twice(p.v + v).x": 6,
    "twice(p.v.y)": 4,
    "twice(ps[1].r + r)": 6,
    "twice(ps[1].v * 2).x": 6,
    "twice(made(r).r)": 3,
}
INTEGERS = {
    # A sum of two unsigned shorts is an int, so nothing wraps.
    "twice(A + A)": 160000,
    "twice(A)": 14464,
    "twice(T(5))": 10,
    "twice(static_cast<T>(70000))": 8928,
    "int(twice(l * 2))": 24,
    "twice(p.i + 1).y": 12,
    "twice(ps[1].i.x)": 8,
}


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "metal"])
@pytest.mark.parametrize("explicit", [False, True], ids=["deduced", "with-explicit"])
def test_a_template_argument_is_deduced_from_the_value(tmp_path, explicit, target):
    lines = [f"    f[{n + 1}] = {call};" for n, call in enumerate(REALS)]
    lines += [f"    o[{n}] = {call};" for n, call in enumerate(INTEGERS)]
    if explicit:
        # A call that names the argument leaves the deduction of the others alone.
        lines += [f"    o[{len(INTEGERS)}] = twice<ushort>(40000);"]
    source = SOURCE % "\n".join(lines)
    if target == "metal":
        path = tmp_path / "kernel.metal"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False)
        target = "vulkan"
    buffers = [
        ("f", [1.5] + [0] * len(REALS)),
        ("i", [0] * (len(INTEGERS) + 1)),
        ("H", [40000, 0]),
    ]
    options = {} if target == "wgsl" else {"narrow_buffer_layout": "source"}
    if target == "wgsl":
        buffers[2] = ("I", [40000])
    reals, integers, _ = kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        dx_layout=target == "directx",
        **options,
    )
    assert dict(zip(REALS, reals[1:])) == REALS
    assert dict(zip(INTEGERS, integers)) == INTEGERS
    assert integers[-1] == (14464 if explicit else 0)


@pytest.mark.parametrize(
    ("declarations", "kept"),
    [
        # An alias template has a type for each argument.
        ("template <typename U> using R = float;", "R<int> f;"),
        # The name stands for something else before the typedef.
        ("struct Q { int R; }; typedef float R;", "R f;"),
        # A name is also a member's.
        ("typedef float R; struct Q { R a; }; struct W { int R; };", "R f;"),
    ],
)
def test_a_name_with_another_meaning_stays(declarations, kept):
    code = (
        f"template <typename U> U twice(U x) {{ return x + x; }}\n{declarations}\n"
        f"kernel void k(device float* o [[buffer(0)]]) {{ {kept} o[0] = twice(1.5f); }}\n"
    )
    assert expand_number_typedefs(MetalPreprocessor(), code) == code


def test_a_chain_of_typedefs_names_the_number():
    code = (
        "template <typename U> U twice(U x) { return x + x; }\n"
        "void f() { typedef float Base; typedef Base R; R x = 1; }\n"
        "void g() { using R = int; R x = 1; }\n"
    )
    found = expand_number_typedefs(MetalPreprocessor(), code)
    assert "float x = 1;" in found
    assert "int x = 1;" in found
    assert "typedef" not in found
    assert "using" not in found
