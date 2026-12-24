"""Value arguments of nested template-ids are canonical literals (issue 1490)."""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <int DIM, typename OffsetT = size_t, bool General = true>
struct Looped {
  int dim; Looped<DIM - 1, OffsetT, General> inner; OffsetT offset{0}; int index{0};
  Looped(int d) : dim(d), inner(d - 1) {}
  void next(const constant int* shape, const constant int64_t* strides) {
    if (dim == 0) return;
    index++; offset += OffsetT(strides[dim - 1]);
    if (index >= shape[dim - 1]) { index = 0; inner.next(shape, strides); offset = inner.offset; }
  }
  OffsetT location() { return offset; }
};
template <typename OffsetT>
struct Looped<1, OffsetT, true> {
  int dim; OffsetT offset{0}; uint index{0};
  Looped(int d) : dim(d) {}
  void next(const constant int*, const constant int64_t* strides) {
    index++; offset = OffsetT(index * strides[0]);
  }
  OffsetT location() { return offset; }
};
// `next_t` names the structure itself from N = 2 on.
template <int N, typename T> struct Pack { using next_t = Pack<N / 2 + 1, T>; T v[N * 2 - 1]; };
template <typename T, int N>
T walk(device const T* x, const constant int* shape, const constant int64_t* strides, uint n) {
  using OffsetT = int;
  typedef Looped<N + 1, OffsetT> loc_t;
  typename Pack<N + 1, T>::next_t p;
  p.v[2] = 0;
  loc_t loc(N + 1);
  for (uint i = 0; i < n; i++) { p.v[2] += x[loc.location()]; loc.next(shape, strides); }
  return p.v[2];
}
template <typename T, int N>
[[kernel]] void run(device const T* x [[buffer(0)]], device T* y [[buffer(1)]],
                    const constant int* shape [[buffer(2)]], const constant int64_t* strides [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) { y[i] = walk<T, N>(x, shape, strides, i); }
template [[host_name("run_f")]] [[kernel]] void run<float, 2>(
    device const float*, device float*, const constant int*, const constant int64_t*, uint);
"""


def _translate(tmp_path, target):
    path = tmp_path / "shader.metal"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_recursive_templates_end_and_have_literal_arguments(tmp_path):
    output = _translate(tmp_path, "metal")
    structures = set(re.findall(r"^struct (\w+)", output, re.MULTILINE))
    looped = {name for name in structures if name.startswith("Looped")}
    assert looped == {"Looped_3_int", "Looped_2_int", "Looped_1_int_true"}
    assert len(re.findall(r"Pack_2_float p;", output)) == 1
    assert "OffsetT" not in output
    assert "Node(" not in output


@pytest.mark.parametrize(
    "target, tool, suffix, options",
    [
        ("directx", "dxc", "hlsl", ["-T", "cs_6_2", "-E", "CSMain"]),
        ("opengl", "glslangValidator", "comp", []),
        ("vulkan", "spirv-as", "spvasm", ["-o", "out.bin"]),
    ],
)
def test_the_program_compiles(tmp_path, target, tool, suffix, options):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    shader = tmp_path / f"out.{suffix}"
    output = _translate(tmp_path, target)
    assert "OffsetT" not in output
    shader.write_text(output)
    completed = subprocess.run(
        [tool, *options, str(shader)], capture_output=True, text=True, cwd=tmp_path
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
