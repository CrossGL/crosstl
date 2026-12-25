"""Metal kernels that use a template of function objects, `Op<float> op; op(a, b)`, for targets without templates."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.template_hiding_objects import (
    rename_template_hiding_objects,
)
from tests.test_translator.test_memory_views import _results

TARGETS = ["directx", "opengl", "vulkan"]

DIRECT = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct Sum {
    T operator()(T a, T b) const { return a + b; }
    T operator()(T a) const { return this->operator()(a, T(100)); }
    T twice(T a) const { return (*this)(a, a); }
};
kernel void k(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Sum<uint> sum;
    dst[0] = sum(src[0], src[1]);
    dst[1] = Sum<uint>()(src[1]);
    dst[2] = sum.twice(src[2]);
}
"""

THROUGH_A_FUNCTION = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct Item { uint at; T value; };
template <typename T> struct Largest {
    Item<T> operator()(Item<T> a, Item<T> b) { return a.value > b.value ? a : b; }
    Item<T> operator()(Item<T> a, T b, uint at) { Item<T> item = {at, b}; return this->operator()(a, item); }
};
template <typename T, typename Op>
uint search(device const T* src, uint count) {
    Op op;
    Item<T> found = {0u, src[0]};
    for (uint at = 1; at < count; at++) { found = op(found, src[at], at); }
    return found.at;
}
kernel void k(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    dst[0] = search<uint, Largest<uint>>(src, 3);
}
"""

HIDING = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct Pair { T most; T sum; };
template <typename T> struct Reducer;
template <typename T> struct Reducer<Pair<T>> {
    T start;
    Reducer(T first) { this->start = first; }
    Pair<T> operator()(Pair<T> pair, T value) { return Pair<T>{max(pair.most, value), pair.sum + value + start}; }
};
template <typename T, typename Tag>
T reduce(T a, T b) { return a * b; }
template <typename T>
void both(device const T* src, device T* dst) {
    dst[2] = reduce<T, int>(src[0], src[1]);
    Reducer<Pair<T>> reduce(100);
    Pair<T> pair = {src[0], src[1]};
    dst[0] = reduce(pair, src[2]).sum;
    { Pair<T> inner = reduce(pair, 1); dst[1] = inner.most; }
}
kernel void k(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    both<uint>(src, dst);
    dst[3] = reduce<uint, float>(src[1], src[2]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_object_that_hides_a_function_template(tmp_path, target):
    _src, dst = _results(tmp_path, target, HIDING, ".metal", [[3, 9, 5], [0] * 4])
    assert dst == [114, 3, 27, 45]


def test_only_called_objects_get_another_name():
    source = """template <typename T> T div(T a, T b) { return a / b; }
struct Tools { float div(float a) { return a; } Op div; };
float div(float a);
kernel void k(device float* o [[buffer(0)]], Tools tools) {
    { auto div = o[0]; o[1] = div; }
    { Op div; o[2] = div(o[0]) + tools.div(o[1]); }
    if (o[0] > div(o[1], 2.0f)) return div(o[0]);
}
"""
    renamed = rename_template_hiding_objects(source)
    assert renamed == source.replace(
        "Op div; o[2] = div(", "Op div_object; o[2] = div_object("
    )


@pytest.mark.parametrize("target", TARGETS)
def test_an_object_in_the_kernel(tmp_path, target):
    """The file has no function template, so nothing but the kernel asks for ``Sum<uint>``."""
    _src, dst = _results(tmp_path, target, DIRECT, ".metal", [[3, 5, 9], [0] * 3])
    assert dst == [8, 105, 18]


@pytest.mark.parametrize("target", TARGETS)
def test_an_operator_that_calls_its_overload(tmp_path, target):
    _src, dst = _results(
        tmp_path, target, THROUGH_A_FUNCTION, ".metal", [[3, 9, 5], [7]]
    )
    assert dst == [1]


def test_wgsl_writes_a_function(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(DIRECT)
    text = crosstl.translate(str(path), backend="wgsl")
    assert re.search(r"fn Sum_uint__operator_call\w*\(", text)
