"""64-bit atomics over buffers of the other sign, and helpers that many kernels call with their own buffers."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import (
    PointerReinterpretationError,
)

from .test_memory_views import _results

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
ALL_ONES = 0xFFFFFFFF
UNSIGNED_EXTREMES = HEADER + """
template <typename T> struct Extremes {
  static inline void apply(device T* o, long at, T v) {
    const ulong bits = ulong(v);
    atomic_min_explicit(reinterpret_cast<device atomic<ulong>*>(o) + at, bits, memory_order_relaxed);
    atomic_max_explicit(reinterpret_cast<device atomic<ulong>*>(o) + at + 1, bits, memory_order_relaxed);
  }
};
kernel void run(device long* o [[buffer(0)]], device const long* v [[buffer(1)]]) {
  Extremes<long>::apply(o, 0, v[0]);
  Extremes<long>::apply(o, 2, v[1]);
}
"""


@pytest.mark.parametrize("target", ("directx", "vulkan"))
def test_unsigned_atomics_over_a_signed_buffer(tmp_path, target):
    # -1 is the largest unsigned value: a signed comparison would keep the other ones.
    before = [5, 0, 5, 0, *[ALL_ONES] * 2, 7, 0]
    result, _ = _results(
        tmp_path,
        target,
        UNSIGNED_EXTREMES,
        ".metal",
        [before, [ALL_ONES, ALL_ONES, 6, 1]],
    )
    assert result == [5, 0, ALL_ONES, ALL_ONES, 6, 1, 6, 1]


def test_a_buffer_that_also_holds_signed_values_is_refused(tmp_path):
    path = tmp_path / "mixed.metal"
    path.write_text(
        UNSIGNED_EXTREMES.replace(
            "  Extremes<long>::apply(o, 2, v[1]);", "  o[2] = o[1] - v[1];"
        ),
        encoding="utf-8",
    )
    with pytest.raises(PointerReinterpretationError):
        crosstl.translate(str(path), "directx", format_output=False)


def test_each_of_many_kernels_calls_helpers_with_its_own_buffer(tmp_path):
    helpers = "".join(
        f"inline uint step{i}(device char* p, uint n) {{ p[{i}] = 'a'; "
        f"return {f'step{i - 1}(p + 1, n)' if i else 'n'}; }}\n"
        for i in range(14)
    )
    kernels = "".join(
        f"kernel void run{i}(device {kind}* out{i} [[buffer(0)]]) "
        f"{{ step13(reinterpret_cast<device char*>(out{i}), 1); }}\n"
        for i in range(45)
        for kind in (("uint", "int", "float")[i % 3],)
    )
    path = tmp_path / "many.metal"
    path.write_text(HEADER + helpers + kernels, encoding="utf-8")
    text = crosstl.translate(str(path), "directx", format_output=False)
    assert len(re.findall(r"\[numthreads", text)) == 45
