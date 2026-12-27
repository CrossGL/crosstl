"""A member type that a specialization names, as the argument that chooses between constrained helpers."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

# PyTorch's sort: the type of the keys of a radix pass is ``radix_bits<T>::type``.
SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T, ::metal::enable_if_t<::metal::is_same_v<T, bool>, bool> = true>
inline T last(bool descending) { return !descending; }
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline T last(bool descending) { return descending ? T(-100.0) : T(100.0); }
template <typename T, ::metal::enable_if_t<!::metal::is_same_v<T, bool> && !::metal::is_floating_point_v<T>, bool> = true>
inline T last(bool descending) { return descending ? T(7) : T(9); }
%s
template <typename T>
kernel void fill(const device T* inp [[buffer(0)]], device T* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  using Key = typename radix_bits<T>::type;
  Key key = i < 2 ? Key(inp[i]) : last<Key>(false);
  out[i] = T(key) + T(0.5);
}
template [[host_name("fill_float")]] kernel void fill<float>(const device float*, device float*, uint);
"""
PRIMARY = "template <typename T> struct radix_bits { using type = uint; };"
OTHER = "template <> struct radix_bits<int> { using type = float; };"
OWN = "template <> struct radix_bits<float> { using type = uint; };"
UNDEFINED = "template <typename T> struct radix_bits;"
FLOATS = "template <typename T> struct radix_bits { using type = float; };"


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "structures",
    [(PRIMARY,), (PRIMARY, OTHER), (UNDEFINED, OTHER, OWN), (FLOATS, OWN)],
    ids=["primary", "primary-beside-another", "own", "own-before-primary"],
)
def test_a_specialized_member_type_chooses_the_helper(tmp_path, target, structures):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE % "\n".join(structures))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    buffers = [("f", [2.75, 3.25, 4.75]), ("f", [0.0, 0.0, 0.0])]
    *_read, written = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 3)
    # The keys are unsigned integers: fractions are gone, and the third is the integers' last value.
    assert written == [2.5, 3.5, 9.5]
