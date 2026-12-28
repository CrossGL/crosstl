"""``volatile`` parameters and locals: no target refuses them, and Metal output of a Metal program keeps them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
template <typename T, typename U>
inline U remainder_of(volatile T x, U y) { return U(x) % y; }
inline float square(volatile float v) { v += 1.0f; return v * v; }
inline float total(volatile float3 v, const volatile int n) { return v.x + v.y + v.z + n; }
inline float sum(float values[2]) { return values[0] + values[1]; }
kernel void k(device float* o [[buffer(0)]], device uint* u [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  volatile uint z = i + 7;
  const volatile float half_of_z = z * 0.5f;
  volatile float row[2] = {1.0f, 2.0f};
  z += 1;
  u[i] = remainder_of(int(i) + 5, 3u) + 10 * z;
  o[i] = square(float(i)) + half_of_z + row[1];
  o[i + 4] = total(float3(i, 1, 2), 4);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_that_a_function_holds(tmp_path, target):
    o, u = kernel_values(
        tmp_path, KERNEL, target, [("f", [0.0] * 8), ("I", [0] * 4)], 4
    )
    assert u == [(i + 5) % 3 + 10 * (i + 8) for i in range(4)]
    assert o[:4] == [(i + 1) ** 2 + (i + 7) * 0.5 + 2 for i in range(4)]
    assert o[4:] == [i + 7 for i in range(4)]


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo", "opencl"])
def test_other_languages_take_the_values(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(KERNEL)
    output = crosstl.translate(str(path), backend=target, format_output=False)
    assert "square(" in output and "volatile" not in output


def test_metal_output_keeps_the_qualifier_of_numbers(tmp_path):
    """PyTorch's ``safe_mod(volatile T x, U y)`` avoids a faulty optimization of Apple's compiler."""
    path = tmp_path / "k.metal"
    path.write_text(KERNEL)
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "square(volatile float v)" in output
    assert "volatile uint z = " in output
    assert "volatile const float half_of_z = " in output
    assert "(volatile int x, uint y)" in output


# A buffer that other threads or the host reach is no value of the function.
SHARED = """shader Shared {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        volatile buffer uint* counts;
        void main() { counts[0] = counts[1] + 1u; }
    }
}
"""


@pytest.mark.parametrize("target", ["opengl", "metal"])
def test_memory_stays_volatile(tmp_path, target):
    path = tmp_path / "k.cgl"
    path.write_text(SHARED)
    output = crosstl.translate(str(path), backend=target, format_output=False)
    assert "volatile" in output
