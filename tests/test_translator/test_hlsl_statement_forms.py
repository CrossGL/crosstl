"""Forms of HLSL statements that other languages lack, or run in another order, compared by the values they compute."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HEAD = """
StructuredBuffer<int> a : register(t0);
RWStructuredBuffer<float> o : register(u1);
"""

# Two elements of one array, chosen while the program runs, and one variable for two parameters.
OVERLAPS = HEAD + """
void swap(inout int x, inout int y) { int t = x; x = y; y = t; }
int both(inout int x, inout int y) { int sum = x + y; x = y; y = sum; return sum; }
[numthreads(1, 1, 1)]
void main() {
    int i = a[0];
    int t[4] = { 1, 2, 3, 4 };
    for (int low = 0, high = i - 2; low < high; low++, high--) swap(t[low], t[high]);
    o[0] = t[0] * 1000 + t[1] * 100 + t[2] * 10 + t[3];
    int3 v = int3(1, 2, 3);
    swap(v[i - 5], v[i - 3]);
    o[1] = v.x * 10 + v.z;
    o[2] = both(t[i - 4], t[i - 3]) + t[1] * 10 + t[2] * 100;
}
"""

# The condition changes what the branches read.
ORDER = HEAD + """
static int count = 0;
int next() { return ++count; }
int add(inout int x) { x += 5; return x; }
[numthreads(1, 1, 1)]
void main() {
    int k = a[0];
    o[0] = next() > 5 ? 1 : count;
    o[1] = add(k) > 3 ? k : 2;
    o[2] = 100 * (next() > 1 && next() > 1 ? count : count * 2);
}
"""

CONDITIONS = HEAD + """
int middle(int x) { return x / 2; }
[numthreads(1, 1, 1)]
void main() {
    int i = a[0];
    float f = 0;
    if (int y = middle(i)) f += y; else f -= y + 100;
    if (int y = middle(i) - 2) f += 1000;
    else if (float z = y + 0.5) f += z * 10;
    else f += 5000;
    o[0] = f;
    f = 0;
    switch (int k = middle(i)) { case 2: f += k * 100; break; default: f = 1; }
    o[1] = f;
    f = 0;
    while (int left = i) { i--; if (i == 3) continue; f += left; }
    o[2] = f;
}
"""

EMPTY_BLOCK = """
cbuffer Unused : register(b0) { };
cbuffer Used : register(b2) { float4 x; };
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() { o[0] = x.y; }
"""


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
@pytest.mark.parametrize(
    "source, expected",
    [
        (OVERLAPS, [4321, 31, 5 + 20 + 500]),
        (ORDER, [1, 10, 300]),
        (CONDITIONS, [7, 200, 5 + 3 + 2 + 1]),
    ],
    ids=["overlapping-arguments", "conditions-first", "declared-conditions"],
)
def test_values(tmp_path, target, source, expected):
    if not validators.available(VALUE_TARGETS[target] or "spirv"):
        pytest.skip(f"no validator for {target}")
    buffers = [("i", [5]), ("f", [0.0] * 3)]
    options = {"dx_layout": True} if target == "directx" else {}
    found = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=".hlsl", **options
    )
    assert found[1] == pytest.approx(expected)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_a_constant_buffer_can_be_empty(tmp_path, target):
    path = tmp_path / "empty.hlsl"
    path.write_text(EMPTY_BLOCK)
    code = crosstl.translate(str(path), target)
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if not validators.available(language):
        pytest.skip(f"no validator for {target}")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log + code
