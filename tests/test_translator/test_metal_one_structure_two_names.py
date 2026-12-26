"""Structures that a Metal program names with and without their namespace, as PyTorch's Distributions kernels do."""

import struct

import pytest

import crosstl

from .test_memory_views import _results

TARGETS = ("directx", "opengl", "vulkan", "slang", "wgsl")
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _floats(*values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


@pytest.mark.parametrize("target", TARGETS)
def test_a_structure_has_one_type_under_two_names(tmp_path, target):
    source = HEADER + """
namespace c10 { namespace metal {
struct Source { float seed; Source(float s) : seed(s) {} float operator()() { seed += 1.0f; return seed; } };
}}
using namespace c10::metal;
template <typename T, typename S> struct Sampler {
  S inner;
  Sampler(const S s) : inner(s) {}
  T sample() { return T(inner()); }
};
template <typename T, typename S> T draw(T a, thread Sampler<T, S>& s) { return a * s.sample(); }
kernel void run(device float* o [[buffer(0)]]) {
  Sampler<float, c10::metal::Source> s(c10::metal::Source(o[0]));
  o[0] = draw<float, Source>(2.0f, s);
}
"""
    result = _results(tmp_path, target, source, ".metal", [_floats(3.0)])[0]
    assert result == _floats(8.0)


def test_two_structures_of_one_name_stay_two_types(tmp_path):
    path = tmp_path / "two.metal"
    path.write_text(HEADER + """
namespace a { struct Item { float v; }; }
namespace b { struct Item { float v; }; }
template <typename T> struct Box { T item; };
kernel void run(device float* o [[buffer(0)]]) {
  Box<a::Item> x; x.item.v = o[0];
  o[0] = x.item.v;
}
""")
    # Whether or not the two names can be told apart here, one is never taken for the other in silence.
    try:
        code = crosstl.translate(str(path), "directx")
    except ValueError:
        return
    assert "Box_a_Item" in code
