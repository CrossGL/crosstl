"""Enumerations and structures declared in a structure or a namespace keep their values in every target."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
# rust-gpu blocks have no single bytes.
BYTE_TARGETS = [target for target in VALUE_TARGETS if target != "rust"]


def _words(layout, *values):
    data = struct.pack(f"<{layout}", *values)
    return "I", list(struct.unpack(f"<{len(data) // 4}I", data))


def _written(tmp_path, source, target, *buffers, groups=1):
    written = kernel_values(
        tmp_path, HEADER + source, target, list(buffers), groups, dx_layout=True
    )
    return written[-1]


@pytest.mark.parametrize("target", BYTE_TARGETS)
def test_enumerations_of_a_structure_are_read_from_a_buffer(tmp_path, target):
    source = """struct Light {
    enum Mode { Off, On = 3, Slow };
    enum class Kind : uchar { Point = 1, Spot };
    float3 direction;
    Mode mode;
    Kind kind;
};
static float weight(Light::Kind kind) { return kind == Light::Kind::Spot ? 2.0f : 1.0f; }
kernel void k(constant Light* lights [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Light::Mode mode = lights[i].mode;
    if (mode == Light::On) o[i] = weight(lights[i].kind);
    else o[i] = float(Light::Mode::Slow) + lights[i].direction.z;
}
"""
    lights = (1.0, 2.0, 3.0, 3, 2), (1.0, 2.0, 3.0, 3, 1), (1.0, 2.0, 0.5, 4, 2)
    host = _words("3f4xiB11x" * 3, *(value for light in lights for value in light))
    written = _written(tmp_path, source, target, host, ("f", [0.0] * 3), groups=3)
    assert written == [2.0, 1.0, 4.5]


SCENE = """#define COUNT 3
%(open)s
// A comment with enum X { a }; and a brace {
struct Outer {
    struct Inner {
        enum Flag : uint { A = 1u << 0, B = 1u << 1, All = A | B };
        enum class Shape { Box = COUNT, Ball } shape;
        enum { Near, Far } side;
        uint flags;
        bool has(Flag f) const constant { return (flags & f) != 0u && flags & All; }
    };
    Inner inner;
    enum Kind { First = Inner::B, Second };
    Kind kind;
};
struct Unrelated { int First; float All; };
%(close)s
struct Base { enum Tone { Low, High = 7 }; Tone tone; };
template <typename T> struct Policy {
    enum Way { Up = 5, Down };
    enum class Sort : ushort { X = 2, Y };
};
template <typename P> int way(int x) {
    typename P::Way w = x > 0 ? P::Up : P::Down;
    switch (w) { case P::Up: return 1; default: return int(w) + int(P::Sort::Y); }
}
using In = %(scope)sOuter::Inner;
kernel void k(constant %(scope)sOuter* all [[buffer(0)]], constant Base& base [[buffer(1)]],
              device int* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    %(scope)sOuter::Inner::Flag f = %(scope)sOuter::Inner::B;
    int n = all[i].inner.has(f) ? 1 : 0;
    if (all[i].inner.shape == %(scope)sOuter::Inner::Shape::Ball) n += 10;
    if (all[i].inner.side == %(scope)sOuter::Inner::Far) n += 100;
    if (all[i].kind == %(scope)sOuter::Second) n += 1000;
    if (base.tone == Base::Tone::High) n += 10000;
    n += In::All * 100000;
    n += way<Policy<float>>(int(i)) * 1000000;
    o[i] = n;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", ("", "scene"))
def test_structures_and_enumerations_nest(tmp_path, name, target):
    source = SCENE % {
        "open": f"namespace {name} {{" if name else "",
        "close": "}" if name else "",
        "scope": f"{name}::" if name else "",
    }
    everything, nothing = (4, 1, 2, 3), (3, 0, 1, 2)
    written = _written(
        tmp_path,
        source,
        target,
        ("i", [*everything, *nothing]),
        ("i", [7]),
        ("i", [0, 0]),
        groups=2,
    )
    assert written == [9311111, 1310000]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_class_template_declares_constants_as_an_enumeration(tmp_path, target):
    source = """template <typename T> struct Op {
    enum { Lanes = 4, Half = Lanes / 2 };
    enum Mode : uint { Sum, Max };
    Mode mode;
    T run(T a, T b) const thread { return mode == Max ? max(a, b) : a + b * T(Half); }
};
kernel void k(constant float* a [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Op<float> op;
    op.mode = i == 0 ? Op<float>::Max : Op<float>::Sum;
    float s[Op<float>::Lanes];
    for (int j = 0; j < Op<float>::Lanes; j++) s[j] = op.run(a[i], a[j]);
    o[i] = s[0] * 100.0f + s[3];
}
"""
    written = _written(
        tmp_path,
        source,
        target,
        ("f", [2.0, 3.0, 4.0, 5.0]),
        ("f", [0.0] * 2),
        groups=2,
    )
    assert written == [205.0, 713.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_static_constant_has_the_value_of_an_enumerator(tmp_path, target):
    source = """enum Sizes { Count = 4, More };
enum class Kind : int { A = 2, B };
struct S {
    static constant constexpr int N = Count;
    static constant constexpr Kind K = Kind::B;
    static constant constexpr Sizes M = More;
};
template <typename P> int f(int x) { return x * P::N + (P::K == Kind::B ? 1 : 0); }
kernel void k(device int* o [[buffer(0)]]) {
    Sizes m = S::M;
    o[0] = S::N;
    o[1] = f<S>(3);
    o[2] = int(m);
}
"""
    assert _written(tmp_path, source, target, ("i", [0] * 3)) == [4, 13, 5]


NAMESPACES = {
    "unscoped": ("enum Mode { Sum, Max = 4 };", "ops::Max", "ops::Mode"),
    "through the enumeration": (
        "enum Mode { Sum, Max = 4 };",
        "ops::Mode::Max",
        "ops::Mode",
    ),
    "scoped": ("enum class Mode : uint { Sum, Max = 4 };", "ops::Mode::Max", "auto"),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("form", NAMESPACES)
def test_an_enumerator_of_a_namespace_keeps_its_value(tmp_path, form, target):
    declaration, enumerator, type_ = NAMESPACES[form]
    source = f"""namespace ops {{ {declaration} }}
int value(ops::Mode mode) {{ return mode == {enumerator} ? int({enumerator}) : 0; }}
kernel void k(device int* o [[buffer(0)]]) {{
    {type_} mode = {enumerator};
    o[0] = int(mode);
    o[1] = value(mode);
    o[2] = value(ops::Mode(0));
}}
"""
    assert _written(tmp_path, source, target, ("i", [9] * 3)) == [4, 4, 0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_two_namespaces_may_name_an_enumeration_alike(tmp_path, target):
    source = """namespace one { enum Mode { Sum, Max }; int f(Mode m) { return m == Max ? 1 : 2; } }
namespace two { enum Mode { Max = 5, Sum }; int f(Mode m) { return m == Max ? 3 : 4; } }
kernel void k(device int* o [[buffer(0)]]) {
    o[0] = one::f(one::Max);
    o[1] = two::f(two::Max);
    o[2] = int(one::Max) * 10 + int(two::Max);
    two::Mode mode = two::Sum;
    o[3] = two::f(mode) * 10 + int(mode);
}
"""
    assert _written(tmp_path, source, target, ("i", [0] * 4)) == [1, 3, 15, 46]


def test_metal_output_declares_what_it_names(tmp_path):
    source = HEADER + SCENE % {"open": "", "close": "", "scope": ""}
    path = tmp_path / "scene.metal"
    path.write_text(source)
    output = crosstl.translate(str(path), backend="metal")
    assert "Outer::Inner" not in output
    assert "Policy_float" not in output or "::Sort" not in output
