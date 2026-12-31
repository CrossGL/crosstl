"""Names of nested namespaces that a Metal program reaches through ``using namespace``."""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
#include <metal_stdlib>
namespace app { namespace draw {
namespace Format { enum { None, Byte, Pair = 5 }; }
namespace Shape { enum { None = 7, Byte = 9 }; struct Size { uint wide; }; }
} }
using namespace metal;
using namespace app::draw;
uint code(uint format) {
    switch (format) { case Format::Byte: return 3; case Format::Pair: return 4; }
    return Shape::None;
}
kernel void run(device uint* result [[buffer(0)]], const device uint* formats [[buffer(1)]]) {
    switch (formats[0]) {
        case Format::Byte: { result[0] = 1; } break;
        case Format::Pair: { result[0] = 2; } break;
    }
    result[1] = code(formats[1]);
    result[2] = code(formats[2]) + Shape::Byte;
    Shape::Size size = { 11 };
    result[3] = size.wide + app::draw::Format::Pair;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_nominated_namespace_is_searched(tmp_path, target):
    result, _formats = kernel_values(
        tmp_path, KERNEL, target, [("I", [0] * 4), ("I", [5, 1, 0])], 1
    )
    assert result == [2, 3, 16, 16]


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_every_target_compiles_the_names(tmp_path, target):
    assert compiled(tmp_path, KERNEL, target, ("compute",))
