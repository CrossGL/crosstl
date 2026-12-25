"""Functions passed to templates by name, and buffers of several kernels, as PyTorch's Indexing kernels use them."""

import re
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


@pytest.mark.parametrize("name", ("Op", "combine"))
@pytest.mark.parametrize("target", TARGETS)
def test_the_name_of_a_function_parameter_is_no_type(tmp_path, target, name):
    source = HEADER + """
template <typename T> static inline T product(T a, T b) { return a * b; }
template <typename T> static inline T least(T a, T b) { return a < b ? a : b; }
template <typename T>
static inline void update(device T* data, int offset, T value, T (*NAME)(T, T)) {
  data[offset] = NAME(data[offset], value);
}
template <typename T> struct At {};
template <> struct At<float> {
  static inline void bin(device float* data, int offset, float value, float (*op)(float, float)) {
    update(data, offset, value, op);
  }
};
template <typename T>
kernel void run(device T* o [[buffer(0)]], device const T* v [[buffer(1)]]) {
  At<T>::bin(o, 0, v[0], product<T>);
  At<T>::bin(o, 1, v[0], least<T>);
}
template [[host_name("run_f")]] kernel void run<float>(device float*, device const float*);
""".replace("NAME", name)
    result, _ = _results(
        tmp_path, target, source, ".metal", [_floats(3, 5), _floats(4)]
    )
    assert result == _floats(12, 4)


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_only_passed_by_name_stays(tmp_path, target):
    # ``least`` calls ``min``, and the program's own template of that name is never instantiated.
    source = HEADER + """
namespace lib {
template <typename T, ::metal::enable_if_t<is_same_v<T, float2>, bool> = true>
inline T min(T a, T b) { return a.x < b.x ? a : b; }
}
struct Ops {
  template <typename T> static T least(T a, T b) { return min(a, b); }
};
template <typename T>
static inline void update(device T* data, int offset, T value, T (*op)(T, T)) {
  data[offset] = op(data[offset], value);
}
template <typename T, T (*Reduce)(T, T)>
kernel void run(device T* o [[buffer(0)]], device const T* v [[buffer(1)]]) {
  update(o, 0, v[0], Reduce);
  update(o, 1, v[0], Reduce);
}
template [[host_name("run_f")]] kernel void run<float, Ops::least<float>>(device float*, device const float*);
"""
    result, _ = _results(
        tmp_path, target, source, ".metal", [_floats(3, 5), _floats(4)]
    )
    assert result == _floats(3, 4)


def test_kernels_with_a_buffer_of_one_name_and_two_types(tmp_path):
    source = HEADER + """
kernel void copy(device uchar* output [[buffer(0)]], device const uchar* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  *(device float*)(output + 4 * i) = *(device const float*)(input + 4 * i);
}
kernel void fill(device uchar* output [[buffer(0)]], device const int* mask [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  if (mask[i] != 0) *(device float*)(output + 4 * i) = 0;
}
kernel void clear(device int* input [[buffer(0)]], device const int* mask [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  if (mask[i] != 0) input[i] = 0;
}
"""
    path = tmp_path / "kernels.metal"
    path.write_text(source, encoding="utf-8")
    text = crosstl.translate(str(path), "directx", format_output=False)
    # The buffer ``input`` of ``clear`` is another one than that of ``copy``, so ``mask`` may share the latter's register.
    registers = dict(re.findall(r"(\w+) : register\((\w+)\)", text))
    assert registers["input"] == registers["mask"] == "t1"
    assert registers["output"] == registers["copy_output"] == "u0"
