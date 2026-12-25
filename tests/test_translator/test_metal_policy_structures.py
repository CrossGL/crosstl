"""Kernels that take structures of static functions as policies, as PyTorch's grid sampler takes its padding."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
TARGETS = ("directx", "opengl", "vulkan", "slang")
COORDINATES = [0.0, 1.0, 2.0, 5.0]

REFLECT = """
template <typename T> static T reflect_at(T in, T low, T high) {
  if (low == high) { return 0; }
  auto span = high - low;
  return fmod(fabs(in - low), span) + low;
}
struct Reflect {
  static float apply(float at, int size, bool corners) {
    if (corners) { at = reflect_at(at, 0.0f, static_cast<float>(size - 1)); }
    else { at = reflect_at(at, -0.5f, size - 0.5f); }
    return at;
  }
  static float source(float at, int size, bool corners) { return apply(at * 2, size, corners); }
};
template <typename Pad, typename T> static T near_value(device const T* input, float at, int n) {
  at = Pad::source(at, n, true);
  return input[int(at)];
}
template <typename Pad> struct Near {
  template <typename T> static T interpolate(device const T* input, float at, int n) {
    return near_value<Pad, T>(input, at, n);
  }
};
template <typename Interp, typename T>
kernel void sample(device T* out [[buffer(0)]], device const T* input [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  out[i] = Interp::template interpolate<T>(input, input[i], 4);
}
template [[host_name("near_reflect")]] kernel void sample<Near<Reflect>, float>(device float*, device const float*, uint);
"""

SELECTED = """
static float2 mirror(float in, float low, float high) {
  if (low == high) { return float2(0.0f, 0.0f); }
  return float2(in - low, 3.0f);
}
struct Zeros {}; struct Mirror {};
template <typename Pad> static float2 source_grad(float at, int size) { return float2(at, 1.0f); }
template <> float2 source_grad<Mirror>(float at, int size) {
  float2 r = mirror(at, 1.0f, float(size - 1));
  return float2(r.x, r.y * 2);
}
static float2 source_grad(float at, int size, int mode) {
  switch (mode) {
    case 0: return source_grad<Zeros>(at, size);
    case 1: return source_grad<Mirror>(at, size);
  }
  return float2(0.0f);
}
"""

CALLS_SELECTED = """
kernel void grad(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  float2 r = source_grad(input[i], 4, int(i) % 2);
  out[i] = r.x + 10 * r.y;
}
"""

IGNORES_SELECTED = """
kernel void copy(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { out[i] = input[i]; }
"""

COMMENTED = """
// Unlike the naive floor(x/y), this handles
static float other(float a) { return a; }
template <typename S, typename A> A mix_of(S a, S b, A t) { return a * (1 - t) + b * t; }
template <typename Pad> static float padded(float x) { return Pad::pad(x); }
struct Twice { static float pad(float x) { return x * 2; } };
template <typename Pad, typename T> static T between(device const T* input, float at) {
  auto left = floor(at);
  auto t = at - left;
  return static_cast<T>(mix_of(padded<Pad>(at), padded<Pad>(at + 1), t));
}
template <typename Pad> struct Linear {
  template <typename T> static T interpolate(device const T* input, float at) { return between<Pad, T>(input, at); }
};
template <typename Interp, typename T>
kernel void blend(device T* out [[buffer(0)]], device const T* input [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  out[i] = other(Interp::template interpolate<T>(input, input[i] + 0.25f));
}
template [[host_name("blend_twice")]] kernel void blend<Linear<Twice>, float>(device float*, device const float*, uint);
"""

BRACED = """
template <typename T> static bool within(T at, T size) { return all(at >= 0 && at < size); }
kernel void pick(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  int2 size = {2, 3};
  int x = int(i);
  out[i] = within({x, x + 1}, size) ? input[i] : -1.0f;
}
"""

PROGRAMS = {
    # A structure's member calls a template that no function calls until ``near_value`` is concrete.
    "template of a policy": (REFLECT, [0.0, 2.0, 1.0, 1.0]),
    # An explicit specialization is the only caller of ``mirror``.
    "helper of a specialization": (SELECTED + CALLS_SELECTED, [10.0, 60.0, 12.0, 64.0]),
    "helper of an unused specialization": (SELECTED + IGNORES_SELECTED, COORDINATES),
    # The comment reads like the start of a definition of ``floor``.
    "library call in a comment": (COMMENTED, [1.0, 3.0, 5.0, 11.0]),
    # ``{x, x + 1}`` deduces nothing, so ``size`` chooses the type that the list has.
    "list in front of a vector": (BRACED, [0.0, 1.0, -1.0, -1.0]),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_kernels_of_policies_translate(tmp_path, name, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + PROGRAMS[name][0])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "template <" not in code


@pytest.mark.parametrize("target", sorted(set(TARGETS) & set(VALUE_TARGETS)))
@pytest.mark.parametrize("name", PROGRAMS)
def test_kernels_of_policies_give_the_values_of_metal(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    buffers = [("f", [0.0] * 4), ("f", COORDINATES)]
    out = kernel_values(tmp_path, HEAD + source, target, buffers, 4)[0]
    assert list(out) == pytest.approx(expected)
