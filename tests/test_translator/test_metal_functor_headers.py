"""Function objects over types of nested namespaces, as PyTorch's EmbeddingBag and Distributions kernels use them."""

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
def test_member_types_of_a_nested_namespace(tmp_path, target):
    source = HEADER + """
namespace lib { namespace detail {
template <typename T> struct Math { using type = T; };
template <> struct Math<short> { using type = float; };
}
template <typename T> using math_t = typename detail::Math<T>::type;
}
using namespace lib;
enum class Mode { SUM, MAX };
template <Mode M, typename T> struct Init { inline math_t<T> operator()() { return 1; } };
template <typename T> struct Init<Mode::MAX, T> { inline math_t<T> operator()() { return -1; } };
template <Mode M, typename T> struct Step {
  inline math_t<T> operator()(math_t<T> a, bool /*first*/, uint32_t /*index*/, math_t<T> b) { return a + b / 2; }
};
template <Mode M, typename T, typename O>
void impl(T x, device O* o) {
  math_t<T> v = Init<M, T>()();
  o[0] = O(Step<M, T>()(v, true, 3, math_t<T>(x)));
}
kernel void run(device float* o [[buffer(0)]], device const int* v [[buffer(1)]]) {
  impl<Mode::SUM>(short(v[0]), o);
  impl<Mode::MAX>(short(v[0]), o + 1);
  impl<Mode::SUM>(v[0], o + 2);
}
"""
    result, _ = _results(tmp_path, target, source, ".metal", [[0, 0, 0], [5]])
    assert result == _floats(3.5, 1.5, 3.0)


# WGSL cannot evaluate the correctly rounded square root of precise::sqrt.
@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "slang"))
def test_a_library_call_does_not_reach_a_template_of_the_program(tmp_path, target):
    source = HEADER + """
namespace c10 { namespace metal {
template <typename T, ::metal::enable_if_t<is_same_v<T, float2>, bool> = true>
inline T sqrt(const T x) { return T(::metal::precise::sqrt(x.x), x.y); }
}}
using namespace c10::metal;
template <typename T>
kernel void run(device T* o [[buffer(0)]], device const T* v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float alpha = static_cast<float>(v[i]);
  o[i] = static_cast<T>(::metal::precise::sqrt(8 * alpha) + ::metal::fast::sqrt(alpha * 2));
}
template [[host_name("run_int")]] kernel void run<int>(device int*, device const int*, uint);
"""
    result, _ = _results(tmp_path, target, source, ".metal", [[0], [8]])
    assert result == [12]


@pytest.mark.parametrize("target", TARGETS)
def test_a_member_array_is_passed_by_reference(tmp_path, target):
    source = HEADER + """
struct Params { array<uint, 2> strides; uint4 n; };
struct Write {
  inline void operator()(device uint* o, const constant array<uint, 2>& s, uint i, uint v) { o[i * s[0] + s[1]] = v; }
};
struct Skip {
  inline void operator()(device uint*, const constant array<uint, 2>&, uint, uint) {}
};
inline void put(device uint* o, const constant array<uint, 2>& s, uint i, uint v) { Write()(o, s, i, v); }
kernel void run(device uint* o [[buffer(0)]], constant Params& p [[buffer(1)]]) {
  Write()(o, p.strides, 0, 4);
  Skip()(o, p.strides, 1, 5);
  put(o, p.strides, p.n.x, 6);
}
"""
    result, _ = _results(
        tmp_path, target, source, ".metal", [[0] * 6, [2, 1, 0, 0, 2, 0, 0, 0]]
    )
    assert result == [0, 4, 0, 0, 0, 6]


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


def test_a_void_function_returns_the_call_of_another_in_wgsl(tmp_path):
    path = tmp_path / "void.cgl"
    path.write_text("""shader S {
    RWStructuredBuffer<int> data @register(u0);
    void put(int at) { data[at] = 1; }
    void choose(int at) { if (at > 1) return put(at); put(0); }
    compute { layout(local_size_x = 1) in; void main() { choose(3); } }
}""")
    code = " ".join(crosstl.translate(str(path), "wgsl").split())
    assert "put(at); return; }" in code
    assert "return put(" not in code
