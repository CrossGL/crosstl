"""Calls and subscripts in which a later part changes what an earlier part names.

GLSL and HLSL evaluate the arguments of a call from the left to the right, and copy an ``inout`` argument in its turn. A
C++ reference is a name for its argument instead. The values were compared with clang++.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

HEADER = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { uint n; uint m; uint k[6]; uvec3 v; uint z; } b;
layout(std430, binding = 1) buffer O { float o[]; };
struct S { uint a[4]; uvec3 v; };
shared uint w;
uint g;
uint up(inout uint q) { q++; return q; }
void put(inout uint x, uint y, uint z) { x += y * 10u + z * 100u; }
uint add(inout uint x, uint y) { x += y; return x * 2u; }
uint two(uint a, uint c) { return a * 100u + c; }
void set(out uint x, uint y) { x = y; }
"""

PROGRAMS = {
    # A place in a storage block.
    "blocks": (
        """
    for (uint i = 0u; i < 6u; i++) b.k[i] = i;
    b.n = 3u; b.m = 4u; uint j = 1u; w = 2u;
    put(b.k[j], j++, j); o[0] = float(b.k[1]);
    put(b.k[j++], j, j++); o[1] = float(b.k[2] * 10u + j);
    o[2] = float(add(b.k[j], up(j)) + j);
    put(b.k[b.n - 3u], up(b.n), b.n); o[3] = float(b.k[0]);
    put(b.k[5], atomicAdd(b.m, 2u), b.m); o[4] = float(b.k[5]);
    put(b.n, atomicAdd(w, 1u), w); o[5] = float(b.n);
    uint t = add(b.n, up(b.n)); o[6] = float(t);
    t = add(b.k[t - t + 1u], t); o[7] = float(t);
    b.n = add(b.n, 1u); o[8] = float(b.n);
""",
        [211, 3324, 23, 440, 645, 324, 1298, 3018, 1300],
    ),
    # A place in a variable, and a call that holds a change of a block.
    "variables": (
        """
    uint x = 3u, j = 1u; S s; for (uint i = 0u; i < 4u; i++) s.a[i] = i;
    s.v = uvec3(1u, 2u, 3u); g = 2u; b.m = 5u; b.n = 1u;
    put(x, x++, 1u); o[0] = float(x);
    put(s.a[j], s.a[j]++, 1u); o[1] = float(s.a[1]);
    put(s.a[j], j = 2u, 1u); o[2] = float(s.a[1] * 10u + s.a[2]);
    put(g, g++, 1u); o[3] = float(g);
    uint t = add(s.a[j--], j) + j; o[4] = float(t);
    t = add(s.a[j], j++) + add(s.v[j], j++); o[5] = float(t);
    set(s.a[j], j--); o[6] = float(s.a[3] * 100u + s.a[2]);
    j = 1u; set(j, add(b.v[j++], 1u)); o[7] = float(j);
    set(x, ((x-- & 1u) == 1u ? b.n++ : 9u)); o[8] = float(x * 10u + b.n);
    t = (((s.a[0] = --b.m) & 1u) == 0u ? 7u : 8u); o[9] = float(t * 10u + s.a[0]);
    t = add(b.k[1], (x = add(b.v.y, 4u))); o[10] = float(t * 100u + x);
""",
        [133, 111, 2312, 122, 7, 474, 303, 2, 12, 74, 2010],
    ),
    # Arguments that the function only reads.
    "values": (
        """
    uint j = 1u; b.n = 3u; b.k[1] = 4u; uint a[2] = uint[2](5u, 6u);
    o[0] = float(two(b.n, ++b.n));
    o[1] = float(two(j, add(b.k[j++], 1u)));
    o[2] = float(two(j, j++ + 1u) + j);
    o[3] = float(two(a[j - 3u], (a[0] = 9u)));
    o[4] = float(two(two(j, --j), two(j, up(j))));
    b.v = uvec3(1u, 2u, 3u); o[5] = float(two(b.v.y, b.v.y++) + b.v.y);
    vec2 h = vec2(j++, 1u); o[6] = h.x * 10.0 + h.y;
""",
        [304, 110, 206, 509, 30403, 205, 31],
    ),
    # Subscripts behind one another, and the elements of an array.
    "subscripts": (
        """
    uint q[3][3]; for (uint i = 0u; i < 9u; i++) q[i / 3u][i % 3u] = i;
    uint j = b.n - b.n + 1u; o[0] = float(q[j][j++]);
    q[j - 1u][j--] = 50u; o[1] = float(q[1][2] * 100u + q[0][2]);
    uint a[3] = uint[3](j, j++, j); o[2] = float(a[0] * 100u + a[1] * 10u + a[2]);
    mat2 m = mat2(1.0, 2.0, 3.0, 4.0); j = 0u; o[3] = m[j][++j];
    q[j--][j] += 7u; o[4] = float(q[1][0]);
    j = 2u; put(q[j--][j], up(j), 1u); o[5] = float(q[2][1]);
    j = 1u; set(j, up(q[j][--j])); o[6] = float(j);
""",
        [4, 5002, 112, 2, 10, 127, 11],
    ),
    # The headers of loops, whose updates run after a ``continue`` too.
    "loops": (
        """
    uint t = 0u, i = 5u, x[4]; for (uint j = 0u; j < 4u; j++) x[j] = j;
    for (uint j = 0u; j < 3u; t += add(x[j], j++)) { } o[0] = float(t);
    for (uint j = b.n++, l = add(b.n, b.m++); j < 3u; b.n++, j++, l += b.n) { if (j == 1u) continue; t += j * l; }
    o[1] = float(t * 100u + b.n);
    for (i = b.n++; b.n < 30u; b.n += 5u, b.v.x--) t += i; o[2] = float(t * 10u + i);
    b.n = 1u; b.k[1] = 1u; b.k[2] = 5u;
    for (; b.k[b.n] > 0u; add(b.k[b.n], b.n++), t += b.n++) { if (t % 2u == 0u) continue; t++; } o[3] = float(t);
    i = 0u; do { t += i; if (i == 1u) continue; t++; } while (add(x[i], i++) < 4u); o[4] = float(t);
    b.m = 40u; do { t++; if (t % 2u == 0u) continue; t += 3u; } while (add(b.m, b.n++) < 100u);
    o[5] = float(t * 100u + b.n);
""",
        [12, 2604, 464, 48, 50, 6206],
    ),
}


def _values(tmp_path, source, target, count, **options):
    words = [("I", [0] * 12), ("f", [0.0] * count)]
    return kernel_values(tmp_path, source, target, words, 1, **options)[1]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_parts_keep_the_order_of_glsl(tmp_path, name, target):
    body, expected = PROGRAMS[name]
    source = HEADER + "void main() {" + body + "}\n"
    values = _values(
        tmp_path,
        source,
        target,
        len(expected),
        suffix=".comp",
        dx_layout=target == "directx",
    )
    assert values == expected


REFERENCES = """
struct S { unsigned a[4]; };
FUNCTION void put(REF x, unsigned y, unsigned z) { x += y * 10u + z * 100u; }
FUNCTION unsigned add(REF x, unsigned y) { x += y; return x * 2u; }
KERNEL {
    unsigned x = 3u, j = 1u; S s; for (int i = 0; i < 4; i++) s.a[i] = i;
    put(x, x++, 1u); o[0] = x + b[0];
    put(s.a[j], j++, j); o[1] = s.a[1] * 1000u + s.a[2];
    unsigned t = add(x, x--); o[2] = t + x;
    t = add(x, (x = 5u)) + add(s.a[j], s.a[j]++); o[3] = t;
}
"""
KERNELS = {
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;",
        "",
        "thread unsigned&",
        "kernel void f(device unsigned* b [[buffer(0)]], device float* o [[buffer(1)]])",
    ),
    ".cu": ("", "__device__", "unsigned&", "__global__ void f(unsigned* b, float* o)"),
    ".hip": (
        "#include <hip/hip_runtime.h>",
        "__device__",
        "unsigned&",
        "__global__ void f(unsigned* b, float* o)",
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", KERNELS)
def test_references_see_what_a_later_argument_changes(tmp_path, suffix, target):
    include, function, reference, kernel = KERNELS[suffix]
    source = REFERENCES.replace("FUNCTION", function).replace("REF ", reference + " ")
    source = include + source.replace("KERNEL", kernel)
    options = {}
    if suffix != ".metal":
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    values = _values(tmp_path, source, target, 4, suffix=suffix, **options)
    assert values == [134, 211002, 801, 30]


def test_metal_passes_the_reference_after_the_step(tmp_path):
    source = tmp_path / "steps.cu"
    source.write_text(
        "__device__ void put(int& x, int y) { x += y * 10; }\n"
        "__global__ void f(int* b) { int x = b[0]; put(x, x++); b[1] = x; }\n"
    )
    code = crosstl.translate(str(source), backend="metal", format_output=False)
    assert code.index("int argument_0 = x++;") < code.index("put(x, argument_0);")


def test_structures_with_steps_in_their_constructor(tmp_path):
    source = """
struct Pair { unsigned x, y; __device__ Pair(unsigned a, unsigned c) : x(a), y(c) {} };
__global__ void f(unsigned* b, float* o) {
    unsigned j = 1u, k = 2u;
    o[0] = j * 100u + Pair((j = k), j).y * 10u + j;
    o[1] = Pair(j++, k++).x + Pair(k, --k).y * 10u;
    o[2] = Pair(j, k).x * 10u + b[0];
}
"""
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    values = _values(tmp_path, source, "directx", 3, suffix=".cu", **options)
    assert values == [122, 22, 30]
