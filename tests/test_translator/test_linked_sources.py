"""Functions that a Metal file declares and another file of its library defines (source option ``linked_sources``)."""

import pytest

from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Pair { int a; int b; };
enum Mode { Plain = 1, Doubled = 2 };
constant int shared_offset = 100;
int weigh(Pair pair, int by);
int weigh(int value, int by);
int chain(int value);
int finish(int value);
"""

KERNEL = """
#include "common.h"
struct Extra { int only_here; };
static int helper(int x) { return x + 1; }
constant int table[2] = {5, 6};
int finish(int value) { return helper(value) * 2; }
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Pair pair = {int(i), 3};
    Extra extra = {table[i]};
    o[4 * i] = weigh(pair, 2);
    o[4 * i + 1] = weigh(int(i), 7);
    o[4 * i + 2] = chain(int(i) + 2);
    o[4 * i + 3] = helper(extra.only_here) + shared_offset;
}
"""

WEIGH = """
#include "common.h"
struct Extra { float other; int value; };
enum { Limit = 1000 };
static int helper(int x) { return x * 10; }
constant int table[3] = {1, 2, 3};
int weigh(Pair pair, int by) {
    Extra extra = {0.5, helper(pair.a) + pair.b};
    return min(extra.value * by, int(Limit)) + table[2] + shared_offset;
}
int weigh(int value, int by) { return helper(value) + by * Doubled; }
"""

CHAIN = """
#include "common.h"
static int helper(int x) { return x - 1; }
int chain(int value) { return finish(helper(value)) + weigh(value, 1); }
kernel void unrelated(device float* o [[buffer(0)]]) { o[0] = 1.0; }
"""


def _files(tmp_path, **changed):
    texts = {"common.h": HEADER, "weigh.metal": WEIGH, "chain.metal": CHAIN}
    texts.update(changed)
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    return [str(tmp_path / "weigh.metal"), str(tmp_path / "chain.metal")]


def _expected(i):
    weighed = min((i * 10 + 3) * 2, 1000) + 3 + 100
    chained = (i + 2) * 2 + (i + 2) * 10 + 2
    return [weighed, i * 10 + 14, chained, [5, 6][i] + 1 + 100]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_linked_functions_compute_the_values_of_the_library(tmp_path, target):
    values = kernel_values(
        tmp_path,
        KERNEL,
        target,
        [("i", [0] * 8)],
        2,
        source_options={"linked_sources": _files(tmp_path)},
    )
    assert values[0] == _expected(0) + _expected(1)
