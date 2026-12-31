"""Metal: ``using Mode = Shared::Mode;`` names an enumeration, and ``Mode::Add`` one of its values."""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
# Aliases of aliases, in namespaces, in a structure and in blocks; a block's own alias hides the one outside.
ALIASES = HEADER + """
enum Plain { ONE = 1, TWO };
namespace M {
enum class Fail { KEEP = 3, FRAME_ONLY = 4 };
namespace N {
using Test = Fail;
typedef Plain Number;
Test first() { return Test::KEEP; }
}
}
namespace M { namespace N { Test second() { return Test::FRAME_ONLY; } } }
namespace Z { using Again = M::N::Test; }
struct Traits { using mode = M::Fail; mode kept; };
int named(Z::Again test) {
    switch (test) { case Z::Again::KEEP: return 10; case Z::Again::FRAME_ONLY: return 20; }
    return 0;
}
kernel void run(device int* out [[buffer(0)]], const device int* in [[buffer(1)]]) {
    using Local = Z::Again;
    typedef M::N::Number Q;
    Local x = in[0] > 0 ? Local::KEEP : Z::Again::FRAME_ONLY;
    Q q = TWO;
    Traits t;
    t.kept = M::N::Test::KEEP;
    out[0] = int(x) + int(q) * 100;
    { using Local = Plain; Local z = ONE; q = z; }
    out[1] = q;
    out[2] = (x == M::N::first()) + (x == M::N::second()) * 2;
    out[3] = t.kept == Local::KEEP;
    out[4] = named(x) + named(Local::FRAME_ONLY);
    out[5] = static_cast<int>(Z::Again::FRAME_ONLY);
}
"""
# The constant has the name of the enumeration behind its type.
CONSTANT = HEADER + """
namespace Shared {
enum class Mode : uint { Add, Mul = 4, Max };
enum class Other : uint { A, B = 7 };
}
constant uint RAW%s;
using Kind = Shared::Mode;
constant Kind Mode = static_cast<Kind>(RAW);
constant bool MULTIPLIES = Mode == Kind::Mul || Mode == Shared::Mode::Max;
kernel void run(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    Shared::Other other = in[0] & 1 ? Shared::Other::A : Shared::Other::B;
    out[0] = MULTIPLIES ? 2 : uint(Mode) + uint(other);
    out[1] = 5;
    if (Mode == Kind::Add) out[1] += 1;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_aliases(tmp_path, target):
    out = kernel_values(tmp_path, ALIASES, target, [("i", [9] * 6), ("i", [1])], 1)[0]
    assert list(out) == [203, 1, 1, 1, 30, 4]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("raw, expected", [(0, [7, 6]), (4, [2, 5])])
def test_a_constant_named_like_its_enumeration(tmp_path, target, raw, expected):
    source = CONSTANT % f" = {raw}"
    out = kernel_values(tmp_path, source, target, [("I", [9, 9]), ("I", [2])], 1)[0]
    assert list(out) == expected


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_enumerations_from_function_constants(tmp_path, target):
    source = CONSTANT % " [[function_constant(0)]]"
    assert compiled(tmp_path, source, target, ("compute",))
    assert compiled(tmp_path, ALIASES, target, ("compute",))
