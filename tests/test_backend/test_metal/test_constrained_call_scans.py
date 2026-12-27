"""Calls of constrained templates: constants of the calling body as arguments, and no scan of the file per call."""

import pytest

from crosstl.backend.Metal import local_template_arguments
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

HEADER = """#include <metal_stdlib>
using namespace metal;
template <int N, typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
T scaled(T x, int k) { return x * T(N) + T(k); }
"""


def _source(count):
    # The parameter `k` has a type that differs per kernel, so each kernel instantiates templates of its own.
    kernels = [
        f"""kernel void k{index}(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
  constexpr int steps = {index + 1};
  float value = o[i];
  o[i] = scaled<steps>(value, 1);
}}
"""
        for index in range(count)
    ]
    return HEADER + "\n".join(kernels)


def test_a_constant_of_the_calling_body_is_the_template_argument():
    code = MetalPreprocessor().preprocess(_source(3))
    for index in range(3):
        assert f"scaled_{index + 1}_float(value, 1)" in code
        assert f"x * float({index + 1}) + float(k)" in code


@pytest.mark.parametrize(
    "owner, name",
    [
        (MetalPreprocessor, "_scan_lexical_brace_scopes"),
        (local_template_arguments, "_scan_constant_values"),
    ],
)
def test_more_calls_do_not_scan_the_file_more_often(monkeypatch, owner, name):
    scan = getattr(owner, name)
    scans = []

    def counted(*arguments):
        if len(arguments[-1]) >= len(HEADER):
            scans.append(name)
        return scan(*arguments)

    monkeypatch.setattr(owner, name, counted)
    numbers = []
    for count in (4, 40):
        scans.clear()
        MetalPreprocessor().preprocess(_source(count))
        numbers.append(len(scans))
    assert numbers[0] == numbers[1] > 0
