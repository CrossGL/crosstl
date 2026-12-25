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


@pytest.mark.parametrize("target", TARGETS)
def test_a_member_of_a_template_passes_a_function_by_name(tmp_path, target):
    source = HEADER + """
enum class Kind { Sum, Largest };
namespace lib {
template <typename T, ::metal::enable_if_t<is_same_v<T, float>, bool> = true>
inline T larger(T a, T b) { return a < b ? b : a; }
template <typename T, ::metal::enable_if_t<!is_same_v<T, float>, bool> = true>
inline T larger(T a, T b) { return max(a, b); }
}
template <typename T> inline T largest(T a, T b) { return ::lib::larger(a, b); }
template <typename T> struct At {};
template <> struct At<float> {
  static inline void bin(device float* data, long at, float v, float (*op)(float, float)) { data[at] = op(data[at], v); }
};
template <> struct At<int> {
  static inline void bin(device int* data, long at, int v, int (*op)(int, int)) { data[at] = op(data[at], v); }
};
template <typename T, Kind K> struct Apply;
template <typename T> struct Apply<T, Kind::Largest> {
  static inline void apply(device T* o, long at, T v) { At<T>::bin(o, at, v, largest<T>); }
};
template <typename T, Kind K>
kernel void run(device T* o [[buffer(0)]], device const T* v [[buffer(1)]]) {
  Apply<T, K>::apply(o, 0, v[0]);
  Apply<T, K>::apply(o, 1, v[0]);
}
template [[host_name("run_f")]] kernel void run<TYPE, Kind::Largest>(device TYPE*, device const TYPE*);
"""
    result, _ = _results(
        tmp_path,
        target,
        source.replace("TYPE", "float"),
        ".metal",
        [_floats(3, 5), _floats(4)],
    )
    assert result == _floats(4, 5)
    result, _ = _results(
        tmp_path, target, source.replace("TYPE", "int"), ".metal", [[3, 5], [4]]
    )
    assert result == [4, 5]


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


@pytest.mark.parametrize("target", TARGETS)
def test_a_constant_that_shares_a_declaration_sizes_an_array(tmp_path, target):
    source = HEADER + """
template <typename T, int BK, int BN>
kernel void run(device T* o [[buffer(0)]], device const T* v [[buffer(1)]],
                uint lane [[thread_index_in_threadgroup]]) {
  constexpr int LDA = BK + 1, LDB = BN + 1;
  threadgroup T As[BK * LDA];
  threadgroup T Bs[BK * LDB];
  As[lane] = v[lane];
  Bs[lane] = v[lane + 1];
  o[lane] = As[lane] + Bs[lane] + LDB;
}
template [[host_name("run_f")]] kernel void run<float, 2, 3>(device float*, device const float*, uint);
"""
    path = tmp_path / "sizes.metal"
    path.write_text(source, encoding="utf-8")
    text = crosstl.translate(str(path), target, format_output=False)
    if target in ("directx", "slang"):
        assert re.search(r"groupshared float \w*As\[6\]", text)
        assert re.search(r"groupshared float \w*Bs\[8\]", text)
