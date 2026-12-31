"""Methods that change their object, called on an object without a name: ``Sum(1).add(2)`` ([over.match.funcs]/5)."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
CHANGED = """
#include <metal_stdlib>
using namespace metal;
struct Sum {
    float total;
    Sum(float t) : total(t) {}
    float add(float x) { total += x; return total; }
};
template <typename T> struct Kept {
    T total = 1;
    T add(T x) { total += x; return total; }
};
kernel void run(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    out[0] = Sum(in[0]).add(in[1]);
    float a = Sum{in[1]}.add(1) * 2;
    out[1] = a;
    out[2] = Kept<float>{}.add(in[1]);
    out[3] = Kept<float>().add(in[0]);
    if (in[0] > 0) out[4] = Sum(1).add(2);
    out[5] = 1 + Sum(1).add(3);
    out[6] = max(Sum(1).add(3), 2.0f);
    out[7] = in[0] > 100 ? 0 : Sum(5).add(3);
}
"""
# ``more`` returns the object that it is called on.
CHAINED = """
#include <metal_stdlib>
using namespace metal;
struct Sum {
    float total;
    Sum(float t) : total(t) {}
    thread Sum& more(float x) { total += x; return *this; }
    float get() const { return total; }
    float add(float x) { total += x; return total; }
};
struct Plain {
    float a = 1;
    float b = 2;
    thread Plain& set(float x) { a = x; return *this; }
    float all() const { return a * 10 + b; }
};
static float done(float x) { return Sum(x).more(2).more(3).get() + x; }
kernel void run(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    out[0] = Sum(in[0]).more(in[1]).get();
    out[1] = Sum(in[0]).more(in[1]).more(3).add(1);
    float t = Plain{}.set(in[1]).all() * 2;
    out[2] = t;
    Plain p = Plain{4, 5}.set(6);
    out[3] = p.all();
    if (in[1] > 1) out[4] = Sum{2}.more(5).get(); else out[4] = Sum{2}.more(6).get();
    out[5] = done(in[0]);
    for (int i = 0; i < 3; i++) out[6] += Sum(float(i)).more(1).get();
}
"""
# The members refer to a variable of the caller and to the kernel's constant.
PROGRAMS = {
    "changed": (CHANGED, [5, 8, 4, 3, 3, 5, 4, 8]),
    "chained": (CHAINED, [5, 9, 64, 65, 7, 9, 6]),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_methods_change_objects_without_a_name(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    buffers = [("f", [0.0] * len(expected)), ("f", [2.0, 3.0])]
    assert kernel_values(tmp_path, source, target, buffers, 1)[0] == expected


@pytest.mark.parametrize("name", PROGRAMS)
def test_metal_output_compiles(tmp_path, name):
    path = tmp_path / "kernel.metal"
    path.write_text(PROGRAMS[name][0], encoding="utf-8")
    compile_where_available(tmp_path, crosstl.translate(str(path), "metal"))
