"""Constrained calls whose arguments are fields of a concretely spelled struct-template receiver.

A kernel template instantiated with ``template [[host_name(...)]] kernel void k<uint>(constant P<uint>& params, ...)``
still spells its receiver ``P<uint>`` when the project materializer selects the constrained overload of a call such
as ``min(pos + 16u, params.nbytes)``. The receiver's fields are typed from the primary template with its arguments
bound, so the selection follows C++ overload resolution instead of refusing the call as untyped. ``uint`` and
``uint32_t`` are one type (MSL 2.1, table 2.1), so ``T min(T, T)`` deduces T from a ``uint`` and a ``uint32_t``
argument. Every source here compiles with the Metal compiler.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.backend.Metal.scalar_literal_types import integer_literal_type

CONSTRAINED_MIN = """#include <metal_stdlib>
using namespace metal;
namespace c10 {
namespace metal {
template <typename T>
::metal::enable_if_t<::metal::is_floating_point_v<T>, T> min(T a, T b) {
  return ::metal::isunordered(a, b) ? NAN : ::metal::min(b, a);
}
template <typename T, typename U>
::metal::enable_if_t<::metal::is_integral_v<T>&& ::metal::is_integral_v<U>, T>
min(T a, U b) {
  return ::metal::min(a, static_cast<T>(b));
}
} // namespace metal
} // namespace c10
using namespace c10::metal;
template <typename idx_type_t = uint32_t>
struct P { idx_type_t base; uint32_t nbytes; };
"""


def _kernel(body, argument="uint"):
    return (
        CONSTRAINED_MIN
        + "template <typename I>\n"
        + "kernel void k(device uint* o [[buffer(0)]], constant P<I>& params [[buffer(1)]],\n"
        + "              uint tid [[thread_position_in_grid]]) {\n"
        + body
        + "}\n"
        + f'template [[host_name("k_{argument}")]] kernel void k<{argument}>(device uint* o [[buffer(0)]],\n'
        + f"    constant P<{argument}>& params [[buffer(1)]], uint tid [[thread_position_in_grid]]);\n"
    )


# Both arguments are uint: the library's min(uint, uint) is as good as min<uint, uint32_t> and wins.
LIBRARY_MIN = _kernel(
    "  uint pos = tid * 16;\n"
    "  o[tid] = min(pos + 16u, params.nbytes) - pos + uint(params.base);\n"
)
# The same call with a local uint32_t argument.
LOCAL_ALIAS_MIN = _kernel(
    "  uint32_t n = params.nbytes;\n"
    "  o[tid] = min(tid * 16u, n) + uint(params.base);\n"
)
# min(int, uint): every library min converts an argument, so the integral template wins.
TEMPLATE_MIN = _kernel(
    "  int r = min(int(tid) - 3, params.nbytes);\n"
    "  o[tid] = uint(r) + params.base;\n"
)
# The dependent field idx_type_t is bound from P<float>; the library's min(float, float) wins.
FLOAT_FIELD_MIN = _kernel(
    "  o[tid] = uint(min(params.base, 2.0f)) + params.nbytes;\n", argument="float"
)


def _translate(tmp_path, source, backend):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile_metal(source, tmp_path):
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        pytest.skip("the Metal toolchain is not available")
    probe = subprocess.run(
        [xcrun, "-sdk", "macosx", "-f", "metal"], capture_output=True, text=True
    )
    if probe.returncode != 0:
        pytest.skip("the Metal toolchain is not available")
    path = tmp_path / "compiled.metal"
    path.write_text(source, encoding="utf-8")
    completed = subprocess.run(
        [
            xcrun,
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(path),
            "-o",
            str(tmp_path / "k.air"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "source", [LIBRARY_MIN, LOCAL_ALIAS_MIN, TEMPLATE_MIN, FLOAT_FIELD_MIN]
)
def test_sources_compile_with_the_metal_compiler(tmp_path, source):
    _compile_metal(source, tmp_path)


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
@pytest.mark.parametrize("source", [LIBRARY_MIN, LOCAL_ALIAS_MIN])
def test_library_min_serves_a_receiver_field_argument(tmp_path, source, backend):
    code = _translate(tmp_path, source, backend)
    assert "min_uint" not in code
    assert "isunordered" not in code
    if backend != "vulkan":
        assert "min(" in code


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_integral_template_serves_a_mixed_sign_receiver_field_argument(
    tmp_path, backend
):
    code = _translate(tmp_path, TEMPLATE_MIN, backend)
    assert "min_int_uint32_t(" in code
    assert "min(a, int(b))" in code


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_dependent_receiver_field_takes_the_bound_argument(tmp_path, backend):
    code = _translate(tmp_path, FLOAT_FIELD_MIN, backend)
    assert "min(params.base, 2.0" in code
    assert "isunordered" not in code


@pytest.mark.parametrize("source", [LIBRARY_MIN, TEMPLATE_MIN])
def test_metal_output_compiles(tmp_path, source):
    _compile_metal(_translate(tmp_path, source, "metal"), tmp_path)


# Each type is the one the Metal compiler's `is_same_v<decltype(literal), T>` confirms.
@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("0", "int"),
        ("42", "int"),
        ("2147483647", "int"),
        ("3000000000", "long"),
        ("42u", "uint"),
        ("4294967296u", "ulong"),
        ("1L", "long"),
        ("1l", "long"),
        ("1UL", "ulong"),
        ("1lu", "ulong"),
        ("0xFF", "int"),
        ("0xFFu", "uint"),
        ("0x80000000", "uint"),
        ("0x100000000", "long"),
        ("0x8000000000000000", "ulong"),
        ("017", "int"),
        ("1LL", None),
        ("08", None),
        ("18446744073709551616", None),
    ],
)
def test_integer_literals_take_their_lex_icon_type(literal, expected):
    assert integer_literal_type(literal) == expected
    assert MetalPreprocessor()._infer_argument_type(literal, {}, {}, {}, {}) == expected


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("(int)n", "int"),
        ("(int)3u", "int"),
        ("(uint32_t)s.x[2]", "uint32_t"),
        ("(long)(a + b)", "long"),
        ("(int)a - (int)b", "int"),
        ("(int)n - 1L", "long"),
        ("(int)f(n)", None),
        ("(Box)n", None),
        ("(n)", "uint"),
    ],
)
def test_c_style_scalar_casts_type_one_complete_operand(argument, expected):
    locals_ = {"n": "uint", "a": "uint", "b": "uint"}
    assert (
        MetalPreprocessor()._infer_argument_type(argument, {}, locals_, {}, {})
        == expected
    )


# Both min arguments are C-style casts, as LayerNorm's `min((int)N_READS, ...)` spells them.
CAST_ARGUMENTS = (
    CONSTRAINED_MIN
    + """kernel void k(device int* o [[buffer(0)]], constant uint& n [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
  constexpr int N_READS = 4;
  o[tid] = min((int)N_READS, (int)n - (int)tid);
}
"""
)
# `1L` is long, so the library's min(long, long) serves the call.
LONG_LITERAL_ARGUMENT = (
    CONSTRAINED_MIN
    + """kernel void k(device long* o [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  o[tid] = min(1L, long(tid));
}
"""
)


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_cast_arguments_select_an_overload(tmp_path, backend):
    _compile_metal(CAST_ARGUMENTS, tmp_path)
    code = _translate(tmp_path, CAST_ARGUMENTS, backend)
    assert "isunordered" not in code


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_long_literal_argument_selects_the_library_overload(tmp_path, backend):
    _compile_metal(LONG_LITERAL_ARGUMENT, tmp_path)
    code = _translate(tmp_path, LONG_LITERAL_ARGUMENT, backend)
    assert "isunordered" not in code
    assert "min(" in code
