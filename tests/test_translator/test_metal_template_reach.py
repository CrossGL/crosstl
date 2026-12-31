"""Metal templates that a program reaches through the member of a structure or by ``::name``.

PyTorch's ``igamma_functor`` calls ``igamma<T>`` from a member template, and that calls other templates, among them
``::erfc`` with a declaration before its definition. The templates below the first one left the program before the
member was a function, and ``::erfc`` was no call of a template at all, so each target but Metal refused the program.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_kernel_on_cpu import run_metal_kernel

SOURCE = """#include <metal_stdlib>
using namespace metal;
namespace lib { namespace math {
template <typename T> inline float log_gamma(const T);
template <typename T> float erfc(T x);
} }
using namespace lib::math;
namespace {
template <typename T> inline float lgamma(const T a) { return log_gamma(a); }
template <typename T> float part(T a, T sign) { float r = 0.5 * ::erfc(sign * a); return r + lgamma(a); }
}
namespace lib { namespace math {
template <typename T> float igamma(T a, T b) { return part(a, b); }
template <typename T> float erfc(T x) { return float(x) + 1; }
template <typename T> inline float log_gamma(const T x) { return x * 2; }
} }
namespace own {
template <typename T> float abs(T x) { return float(x) * 100; }
template <typename T> float both(T x) { return ::fabs(x) + ::metal::abs(x) + abs(x); }
}
struct Functor { template <typename T> inline float operator()(const T a, const T b) { return lib::math::igamma(a, b); } };
template <typename T> float twice(T x) { return x * 2; }
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Functor f;
    o[0] = f(o[0], o[1]); o[1] = f(int(o[1]), int(o[2])); o[2] = ::twice(o[2]) + ::own::both(-3.0f);
}
"""


@pytest.mark.parametrize("target", ["metal", *VALUE_TARGETS])
def test_templates_behind_a_member_are_instantiated(tmp_path, target):
    buffers = [("f", (3.0, 4.0, 5.0))]
    if target == "metal":
        path = tmp_path / "kernel.metal"
        path.write_text(SOURCE)
        text = crosstl.translate(str(path), "metal", format_output=False)
        values = run_metal_kernel(tmp_path, text, buffers)
    else:
        values = kernel_values(tmp_path, SOURCE, target, buffers, 1)

    assert values == [[12.5, 18.5, -284.0]]


def test_a_name_of_the_global_namespace_does_not_reach_a_namespace(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text("""#include <metal_stdlib>
        using namespace metal;
        namespace own { template <typename T> float exp(T x) { return x * 100; }
        template <typename T> float both(T x) { return ::exp(x) + exp(x); } }
        kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = own::both(o[i]); }
        """)
    text = crosstl.translate(str(path), "opengl", format_output=False)

    assert "exp(x) + exp_float(x)" in text
