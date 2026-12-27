"""Templates of a shared header that a kernel does not use, or that an overload of a library function hides."""

import re

import pytest

import crosstl

TARGETS = ("directx", "opengl", "vulkan", "slang")


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search("numthreads|local_size_x|GLCompute", code)
    return code


FILL = """
template <typename T>
kernel void fill(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = T(1); }
template [[host_name("fill_float")]] kernel void fill<float>(device float*, uint);
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_unused_helper_that_calls_an_unused_template(tmp_path, target):
    source = """
template <typename T>
inline void position(T index, thread T out[4], constant long* sizes) {
  for (uint i = 0; i < 4; ++i) { out[i] = index % T(sizes[i]); index /= T(sizes[i]); }
}
inline long offset(long index, constant long* sizes) {
  long at[4];
  position(index, at, sizes);
  return at[0] + at[1];
}
inline long twice(long index, constant long* sizes) { return offset(index, sizes) * 2; }
"""
    code = _translate(tmp_path, source + FILL, target)
    assert "position" not in code
    assert "twice" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_int64_t_and_long_are_one_type(tmp_path, target):
    source = """
template <typename T, typename U>
U advance(device const T* values, U first, U count) { return values[first] > T(0) ? first + count : first; }
kernel void run(device int* o [[buffer(0)]], constant int64_t* n [[buffer(1)]],
                device const float* v [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  long start = 0;
  uint8_t small = 1;
  uchar other = 2;
  o[i] = int(advance(v, start, n[i])) + int(advance(v, small, other));
}
"""
    _translate(tmp_path, source, target)


@pytest.mark.parametrize("target", TARGETS)
def test_an_instantiation_named_from_the_global_scope(tmp_path, target):
    source = """
namespace lib { namespace metal {
template <typename T>
kernel void copy(device T* o [[buffer(0)]], device const T* a [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { o[i] = a[i]; }
} }
template [[host_name("copy_float")]] kernel void ::lib::metal::
    copy<float>(device float*, device const float*, uint);
"""
    _translate(tmp_path, source, target)


def test_a_library_call_is_no_call_of_an_overload_with_its_name(tmp_path):
    source = """
namespace lib { namespace metal {
template <typename T>
inline ::metal::enable_if_t<!::metal::is_same_v<T, long>, T> largest(T v) { return T(::metal::simd_max(v)); }
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline T simd_max(T v) { return T(::metal::simd_max(v)); }
template <typename T, ::metal::enable_if_t<::metal::is_integral_v<T>, bool> = true>
inline T simd_max(T v) { return ::metal::simd_max(v); }
inline float2 simd_max(float2 v) { return float2(::metal::simd_max(v.x), ::metal::simd_max(v.y)); }
template <typename T>
struct MaxOp { static T reduce(T v) { return lib::metal::simd_max(v); } };
} }
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  o[i] = lib::metal::largest(o[i]);
}
"""
    assert "WaveActiveMax" in _translate(tmp_path, source, "directx")


@pytest.mark.parametrize("target", TARGETS)
def test_an_overload_without_a_pack_is_chosen_for_one_argument(tmp_path, target):
    source = """
template <typename T>
inline int total(T value) { return int(value); }
template <typename T, typename... Rest>
inline int total(T value, Rest... rest) { return int(value) + total(rest...); }
template <typename... Values>
inline int all(Values... values) { return total(values...); }
kernel void run(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  o[i] = all(1.5f) + all(2, 3u, 4.0f);
}
"""
    _translate(tmp_path, source, target)


@pytest.mark.parametrize("target", TARGETS)
def test_short_enumerator_names_are_template_arguments(tmp_path, target):
    source = """
enum class Mode { SUM = 0, MAX };
template <Mode M, typename T>
struct Init { inline T operator()() { return 0; } };
template <typename T>
struct Init<Mode::MAX, T> { inline T operator()() { return T(-7); } };
template <Mode M, typename T>
void store(device T* o, uint i) { Init<M, T> init; o[i] = init(); }
kernel void run(device float* o [[buffer(0)]], constant Mode& mode [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  switch (mode) {
    case Mode::SUM: store<Mode::SUM>(o, i); break;
    case Mode::MAX: store<Mode::MAX>(o, i); break;
  }
}
"""
    assert "7" in _translate(tmp_path, source, target)
