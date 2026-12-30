"""``old = b[i].n++`` and other changes of memory whose value an expression reads, in the order the source has."""

import pytest

from tests.kernel_value_helpers import kernel_values, run_code

# The buffer's structure has 32 bytes in Metal and 28 without the padding, so it is stored as words.
KERNEL = """#include <metal_stdlib>
using namespace metal;
struct S { float3 p; uint n; %s };
kernel void k(device S* s [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint old = s[i].n++;
    o[0] = float(old);
    o[1] = float(--s[i].n);
    uint t = (s[i].n = 7u);
    o[2] = t;
    o[s[i].n++] = 3.0;
    uint z = (s[i].n += 2);
    o[3] = z;
    o[4] = s[i].n > 9 && s[i].n-- == 10 ? float(s[i].n) : -1.0;
    while (s[i].n-- > 5) o[5] += 1.0;
    o[6] = float(s[i].n);
}
"""

# A function reads or changes what the same expression steps.
BLOCK = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { uint n; uint m; uint k[4]; } b;
layout(std430, binding = 1) buffer O { float o[]; };
uint get() { return b.n; }
uint tick() { b.m += 3u; return b.m; }
void main() {
    o[0] = float(get() * 100u + b.n++);
    o[1] = float(tick() * 100u + b.m++);
    o[2] = float(get() * 100u + --b.n);
    b.k[b.n++ - 5u] = 9u;
    o[3] = float(b.k[0] * 10u + b.n);
    uint w = b.k[2] + (b.k[2] += 2u);
    o[4] = float(w);
    b.k[0] = b.k[1] = 3u;
    o[5] = float(b.k[0] * 10u + b.k[1]);
    for (uint i = b.k[1]++; b.k[1]++ < 8u; i++) o[6] += float(i);
    bool t = o[7] < 1.0 && b.m++ > 2u;
    o[7] = float(b.m) + (t ? 0.5 : 0.0);
}
"""

GLOBALS = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { float o[]; };
int g = 5, h = 2;
int get() { return g; }
int tick() { g += 3; return g; }
int two(int a, int c) { return a * 100 + c; }
void main() {
    o[0] = float(get() * 10 + g++);
    o[1] = float(tick() * 10 + g++);
    o[2] = float(two(get(), g++));
    o[3] = float(tick() + (g = 2) * 100);
    o[4] = float(get() + (h = tick()) * 100);
    o[5] = float(vec3(get(), g++, get()).x);
    if (get() == 6 && g++ == 6) o[6] = float(g);
    int k = get() > 0 ? g++ + tick() : 0;
    o[7] = float(k);
}
"""

TARGETS = ["vulkan", "directx", "opengl", "slang", "wgsl"]


def _values(tmp_path, source, target, buffers, suffix, **options):
    dx_layout = target == "directx"
    return kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=dx_layout,
        **options,
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("members", ["", "uchar4 c; ushort h;"])
def test_a_buffer_of_words_is_stepped_inside_expressions(tmp_path, members, target):
    if members and target in ("directx", "slang"):
        # Their buffers hold bytes and halves without words.
        members = "uint c;"
    buffers = [("I", [0, 0, 0, 0, 5, 0, 0, 0]), ("f", [0.0] * 10)]
    values = _values(tmp_path, KERNEL % members, target, buffers, ".metal")
    assert values[1] == [5, 5, 7, 10, 9, 4, 4, 3, 0, 0]
    assert values[0][4] == 4


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("layout", ["std430", "std140"])
def test_a_function_sees_the_block_before_the_step(tmp_path, layout, target):
    source = BLOCK.replace("std430, binding = 0", f"{layout}, binding = 0")
    words = [5, 7, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]
    buffers = [("I", words), ("f", [0.0] * 8)]
    expected = run_code(tmp_path, "glsl", source, buffers, 1)
    assert expected[1][:3] == [505.0, 1010.0, 605.0]
    assert _values(tmp_path, source, target, buffers, ".comp") == expected


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_sees_the_variable_before_the_step(tmp_path, target):
    buffers = [("f", [0.0] * 8)]
    expected = run_code(tmp_path, "glsl", GLOBALS, buffers, 1)
    assert expected[0][:4] == [55.0, 99.0, 1010.0, 214.0]
    assert _values(tmp_path, GLOBALS, target, buffers, ".comp") == expected
