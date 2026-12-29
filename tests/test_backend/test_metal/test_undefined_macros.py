"""Macros that a Metal source calls at namespace scope without a definition, such as those of a missing header."""

import pytest

import crosstl
from crosstl.backend.Metal.MetalParser import MetalParserError

KERNEL = """
#include <metal_stdlib>
using namespace metal;
kernel void fill(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = 1; }
"""


def _translate(tmp_path, source, target="directx"):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl", "metal"])
@pytest.mark.parametrize(
    "call",
    [
        "make_kernels(fill, float)",
        'instantiate_kernel("fill_float", fill, float);',
        "namespace inner { make_kernels(fill, float) }",
    ],
)
def test_an_undefined_macro_is_refused(tmp_path, call, target):
    with pytest.raises(
        MetalParserError, match=r"'\w+\(\.\.\.\)' at namespace scope"
    ) as error:
        _translate(tmp_path, KERNEL + call + "\n", target)
    assert "line 5" in str(error.value)


def test_a_macro_that_expands_to_nothing_is_no_fault(tmp_path):
    source = KERNEL + "#define make_kernels(...)\nmake_kernels(fill, float)\n"
    assert "out" in _translate(tmp_path, source)


def test_pragmas_may_stand_between_declarations(tmp_path):
    assert "out" in _translate(tmp_path, KERNEL + '_Pragma("clang diagnostic push")\n')
