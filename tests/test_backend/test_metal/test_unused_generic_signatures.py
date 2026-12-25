"""Generic functions whose signature only an instantiation can spell, in programs that name them in unused code."""

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
namespace lib { namespace metal {
template <typename T>
::metal::enable_if_t<::metal::is_floating_point_v<T>, T> smallest(T a, T b) { return ::metal::isunordered(a, b) ? NAN : ::metal::min(a, b); }
template <typename T, typename U>
::metal::enable_if_t<::metal::is_integral_v<T>&& ::metal::is_integral_v<U>, T> smallest(T a, U b) { return ::metal::min(a, T(b)); }
inline bfloat smallest(bfloat a, bfloat b) { return bfloat(::metal::min(float(a), float(b))); }
} }
template <typename T> inline T least(T a, T b) { return ::lib::metal::smallest(a, b); }
template <typename T, int Op> struct Apply;
template <typename T> struct Apply<T, 0> { static inline T run(T a, T b) { return least<T>(a, b); } };
template <> struct Apply<long, 0> { static inline long run(long a, long b) { return a; } };
template <typename T> kernel void k(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = Apply<T, 0>::run(o[i], T(2)); }
template [[host_name("kf")]] kernel void k<float>(device float*, uint);
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "signatures.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend, source_backend="metal", format_output=False
    )


@pytest.mark.parametrize("backend", ("metal", "directx", "vulkan"))
def test_an_unused_caller_does_not_keep_such_a_function(tmp_path, backend):
    output = _translate(tmp_path, SOURCE, backend)

    assert "enable_if" not in output


def test_the_instantiations_that_a_kernel_calls_are_kept(tmp_path):
    output = _translate(tmp_path, SOURCE)

    assert "return smallest_float(a, b);" in output
    assert "float least(" not in output
