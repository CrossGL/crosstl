"""``wanted ? pointer : nullptr`` over memory of a constant structure, as PyTorch's Pooling kernels pass it."""

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import (
    PointerReinterpretationError,
)

from .test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Params { array<int, 4> strides; array<int, 4> sizes; int wants; };
int pick(constant int* sizes, constant int* strides, bool both, uint i) {
  int result = sizes[i];
  if (TEST) result += strides[i];
  return result;
}
kernel void run(device int* o [[buffer(0)]], constant Params& p [[buffer(1)]]) {
  bool wants = p.wants != 0;
  auto strides = p.strides.data();
  auto sizes = p.sizes.data();
  o[0] = pick(sizes, wants ? strides : nullptr, wants, 1);
  o[1] = pick(sizes, wants ? nullptr : strides, !wants, 2);
}
"""


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "slang", "wgsl"))
def test_a_pointer_that_another_value_tells_from_null(tmp_path, target):
    params = [1, 2, 3, 4, 10, 20, 30, 40, 1]
    result = _results(
        tmp_path, target, SOURCE.replace("TEST", "both"), ".metal", [[0, 0], params]
    )[0]
    assert result == [22, 30]


@pytest.mark.parametrize("test", ("strides", "strides != nullptr", "sizes != strides"))
@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_a_test_of_such_a_pointer_is_not_answered_wrongly(tmp_path, target, test):
    path = tmp_path / "tested.metal"
    path.write_text(SOURCE.replace("TEST", test), encoding="utf-8")
    with pytest.raises((PointerReinterpretationError, ValueError)):
        crosstl.translate(str(path), target, format_output=False)
