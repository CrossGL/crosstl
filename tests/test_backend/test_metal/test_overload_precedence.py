"""A constrained template is ranked against a visible non-template overload where C++ proves the winner."""

import pytest

import crosstl
from crosstl.backend.Metal.overload_precedence import (
    exact_declaration_outranks,
    exact_template_outranks,
)
from crosstl.backend.Metal.preprocessor import (
    MetalPreprocessor,
    MetalTemplateSpecializationError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T, enable_if_t<!is_same_v<T, long>, bool> = true>
inline T total(T val) {{ return val + T(1); }}
inline {competitor_return} total({competitor}) {{ return {competitor_body}; }}
kernel void k(device float* out [[buffer(0)]], device float2* out2 [[buffer(1)]],
              device int* ints [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
  {call}
}}
"""


def _translate(tmp_path, competitor, call, competitor_return="float2", body="val"):
    path = tmp_path / "total.metal"
    path.write_text(
        SOURCE.format(
            competitor=competitor,
            competitor_return=competitor_return,
            competitor_body=body,
            call=call,
        )
    )
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_scalar_call_selects_the_template_over_a_vector_overload(tmp_path):
    output = _translate(tmp_path, "float2 val", "float x = out[i]; out[i] = total(x);")
    assert "out_[i] = total_float(x);" in output
    assert "float total_float(float val)" in output


def test_integer_call_selects_the_template_over_a_float_overload(tmp_path):
    output = _translate(
        tmp_path,
        "float val",
        "int n = ints[i]; ints[i] = total(n);",
        competitor_return="float",
    )
    assert "total_int(n)" in output


@pytest.mark.parametrize(
    "competitor,competitor_return,call,kept",
    (
        (
            "float2 val",
            "float2",
            "float2 v = out2[i]; out2[i] = total(v);",
            "= total(v);",
        ),
        # Another spelling of the argument's type.
        ("int32_t val", "int", "int n = ints[i]; ints[i] = total(n);", "= total(n);"),
    ),
)
def test_exact_non_template_overload_is_selected(
    tmp_path, competitor, competitor_return, call, kept
):
    output = _translate(tmp_path, competitor, call, competitor_return)
    assert kept in output
    assert "total_" not in output


def test_each_call_selects_its_own_overload(tmp_path):
    """The shape of PyTorch's radix sort keys: exclusive templates and an ordinary function for ``long``."""
    path = tmp_path / "keys.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
template <typename T>
inline ::metal::enable_if_t<::metal::is_floating_point_v<T>, uint> to_key(T val, bool desc) {
  return desc ? 0u : as_type<uint>(val);
}
template <typename T>
inline ::metal::enable_if_t<!::metal::is_floating_point_v<T> && ::metal::is_signed_v<T>, uint>
to_key(T val, bool desc) { return desc ? 1u : uint(val); }
inline ulong to_key(long val, bool desc) { return desc ? 2ul : as_type<ulong>(val); }
template <typename T>
kernel void keys(device const T* in [[buffer(0)]], device uint* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  T v = in[i];
  out[i] = uint(to_key(v, /*desc=*/false));
}
template [[host_name("keys_f")]] kernel void keys<float>(device const float*, device uint*, uint);
template [[host_name("keys_i")]] kernel void keys<int>(device const int*, device uint*, uint);
template [[host_name("keys_l")]] kernel void keys<long>(device const long*, device uint*, uint);
""")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    kernels = {
        name: output.split(f"kernel void {name}(")[1].split("}")[0]
        for name in ("keys_f", "keys_i", "keys_l")
    }
    assert "to_key_float(v, false)" in kernels["keys_f"]
    assert "to_key_int(v, false)" in kernels["keys_i"]
    assert "to_key(v, false)" in kernels["keys_l"]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_non_template_overload_of_an_enclosing_namespace_is_not_selected(
    target, tmp_path
):
    """The template hides it, so an exact match there proves nothing."""
    source = """#include <metal_stdlib>
    int pick(int value) { return 2; }
    namespace inner {
    template <typename T, metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int pick(T value) { return 1; }
    int use(int value) { return pick(value); }
    }
    kernel void k(device int* out [[buffer(0)]]) { out[0] = inner::use(3) + 10 * pick(3); }
    """
    assert list(kernel_values(tmp_path, source, target, [("i", [0])], 1)[0]) == [21]


@pytest.mark.parametrize(
    "argument_types,competitor,expected",
    (
        (["int", "bool"], ["int32_t a", "bool b"], True),
        (["int"], ["int a", "int b = 0"], True),
        (["int"], ["long a"], False),
        (["int"], ["thread int& a"], False),
        ([None], ["int a"], False),
        (["int", "int"], ["int a"], False),
    ),
)
def test_exact_declaration_outranks(argument_types, competitor, expected):
    assert (
        exact_declaration_outranks(MetalPreprocessor(), argument_types, competitor)
        is expected
    )


@pytest.mark.parametrize(
    "competitor,competitor_return,call",
    (
        # A reference parameter of the argument's type is also an exact match.
        ("thread const float& val", "float", "float x = out[i]; out[i] = total(x);"),
        # A competitor type the proof cannot read.
        ("Custom val", "float", "float x = out[i]; out[i] = total(x);"),
    ),
)
def test_unproven_precedence_is_still_refused(
    tmp_path, competitor, competitor_return, call
):
    source_competitor = competitor
    prelude = "struct Custom { float v; };\n" if "Custom" in competitor else ""
    with pytest.raises(MetalTemplateSpecializationError, match="unproven precedence"):
        path = tmp_path / "total.metal"
        path.write_text(
            prelude
            + SOURCE.format(
                competitor=source_competitor,
                competitor_return=competitor_return,
                competitor_body=(
                    "Custom{0.0f}.v"
                    if "Custom" in competitor
                    else competitor_return + "(val)"
                ),
                call=call,
            )
        )
        crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize(
    "template_parameters,bindings,arguments,competitor,expected",
    (
        ("T val", {"T": "float"}, ["float"], ["float2 val"], True),
        ("T val", {"T": "int"}, ["int"], ["uint val"], True),
        ("T a, T b", {"T": "half"}, ["half", "half"], ["half a", "float b"], True),
        ("T val", {"T": "float2"}, ["float2"], ["float2 val"], False),
        ("T val", {"T": "int"}, ["int"], ["int32_t val"], False),
        ("thread const T& val", {"T": "float"}, ["float"], ["float2 val"], False),
        ("T val", {"T": "float"}, ["float"], ["thread float2& val"], False),
        ("T val", {"T": "float"}, [None], ["float2 val"], False),
        ("T val", {"T": "float"}, ["Custom"], ["float2 val"], False),
        # The template does not match its argument exactly.
        ("float val", {}, ["half"], ["float2 val"], False),
        ("T val", {"T": "float"}, ["float"], [], False),
    ),
)
def test_exact_template_outranks(
    template_parameters, bindings, arguments, competitor, expected
):
    assert (
        exact_template_outranks(
            MetalPreprocessor(), template_parameters, bindings, arguments, competitor
        )
        is expected
    )
