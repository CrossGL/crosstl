"""A kernel translates the same way whatever other kernels its file, or its call, holds."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

DECLARATIONS = """
#include <metal_stdlib>
using namespace metal;
struct Bytes { uchar b[COUNT]; };
struct alignas(4) Row { uchar v[16]; };

struct Loader {
  const device float* src;
  threadgroup float* dst;
  Loader(const device float* s, threadgroup float* d, uint lane) : src(s + 4 * lane), dst(d + 4 * lane) {}
  void load() const {
    for (short i = 0; i < 2; i++) {
      *((threadgroup Row*)(&dst[i * 16])) = *((const device Row*)(&src[i * 16]));
    }
  }
};

void add(const thread uchar* bytes, thread uint& sum) {
  for (int i = 0; i < COUNT; i++) sum += bytes[i] * (i + 1);
}
"""
# Copies rows of 16 bytes into workgroup memory, which needs the pointers of its structure as indices.
TILES = """
[[kernel]] void tiles(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                      uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float t[32];
  Loader loader(x, t, lane);
  loader.load();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  y[lane] = t[lane] + t[16 + 4 * lane];
}
"""
# Passes the bytes of a local structure to a function.
SUMS = """
[[kernel]] void sums(const device uint* w [[buffer(0)]], device uint* y [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  const device uchar* ws = (const device uchar*)w;
  Bytes local = *((const device Bytes*)(ws + COUNT * gid));
  uint sum = 0;
  add((const thread uchar*)&local, sum);
  y[gid] = sum;
}
"""
BOTH = """
[[kernel]] void both(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                     const device uint* w [[buffer(2)]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float t[32];
  Loader loader(x, t, lane);
  loader.load();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Bytes local = *((const device Bytes*)((const device uchar*)w + COUNT * lane));
  uint sum = 0;
  add((const thread uchar*)&local, sum);
  y[lane] = t[16 + 4 * lane] + float(sum);
}
"""
GROUP = {"threadgroup_size": [4, 1, 1]}
FLOATS = [index * 0.5 for index in range(32)]


def words(count):
    data = bytes((7 * index + 3) % 256 for index in range(4 * count))
    sums = [
        sum(
            value * (i + 1)
            for i, value in enumerate(data[count * k : count * k + count])
        )
        for k in range(4)
    ]
    return [
        int.from_bytes(data[k : k + 4], "little") for k in range(0, len(data), 4)
    ], sums


@pytest.mark.parametrize(
    "target, count",
    [*((target, 12) for target in VALUE_TARGETS), ("directx", 80), ("opengl", 80)],
)
def test_two_kernels_of_one_call(tmp_path, target, count):
    path = tmp_path / "kernels.metal"
    path.write_text((DECLARATIONS + TILES + SUMS).replace("COUNT", str(count)))
    codes = crosstl.translate_entries(
        str(path), target, ["tiles", "sums"], format_output=False, source_options=GROUP
    )
    given, sums = words(count)
    language = VALUE_TARGETS[target]
    buffers = [("f", FLOATS), ("f", [0.0] * 4)]
    (tmp_path / "tiles").mkdir()
    assert run_code(tmp_path / "tiles", language, codes["tiles"], buffers, 1)[1] == [
        FLOATS[lane] + FLOATS[16 + 4 * lane] for lane in range(4)
    ]
    buffers = [("I", given), ("I", [0] * 4)]
    (tmp_path / "sums").mkdir()
    values = run_code(tmp_path / "sums", language, codes["sums"], buffers, 4)
    assert values[1] == sums


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_one_kernel_that_does_both(tmp_path, target):
    given, sums = words(12)
    values = kernel_values(
        tmp_path,
        (DECLARATIONS + BOTH).replace("COUNT", "12"),
        target,
        [("f", FLOATS), ("f", [0.0] * 4), ("I", given)],
        1,
        source_options=GROUP,
    )
    assert values[1] == [FLOATS[16 + 4 * lane] + sums[lane] for lane in range(4)]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_a_kernel_ignores_the_others_of_its_file(tmp_path, target):
    declarations = DECLARATIONS.replace("COUNT", "12")
    for name, source in (("whole", TILES + SUMS), ("alone", SUMS)):
        path = tmp_path / f"{name}.metal"
        path.write_text(declarations + source.replace("COUNT", "12"))
    whole, alone = (
        crosstl.translate(
            str(tmp_path / f"{name}.metal"),
            backend=target,
            entry_point="sums",
            format_output=False,
        )
        for name in ("whole", "alone")
    )
    assert whole == alone
