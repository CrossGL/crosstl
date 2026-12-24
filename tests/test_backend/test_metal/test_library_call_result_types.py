"""Constrained calls whose arguments are calls: nested constrained calls and Metal library calls.

``min(4.0f, max(0.0f, x[i]))`` with constrained ``min`` and ``max`` templates in the source, as PyTorch's
``c10::metal`` declares them, binds the inner ``max`` before the outer ``min`` can use its type
(constrained_call_references.py). A call to a Metal library function that the source does not declare, such as
``fabs(x[i])``, has the type ``T`` of its arguments when they all have one type ``T`` (library_call_result_types.py).
The Metal compiler confirms each overload selection: a source template whose result type is a marker struct shows
which candidate a call selects.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.library_call_result_types import (
    LIBRARY_SAME_TYPE_FUNCTIONS,
    library_call_result_type,
)

CONSTRAINED = """#include <metal_stdlib>
using namespace metal;
namespace lib {
template <typename T, typename U>
enable_if_t<is_integral_v<T> && is_integral_v<U>, T> max(T a, U b) {
  return ::metal::max(a, static_cast<T>(b));
}
template <typename T, typename U>
enable_if_t<is_integral_v<T> && is_integral_v<U>, T> min(T a, U b) {
  return ::metal::min(a, static_cast<T>(b));
}
template <typename T>
enable_if_t<is_floating_point_v<T>, T> max(T a, T b) {
  return isunordered(a, b) ? NAN : ::metal::max(b, a);
}
template <typename T>
enable_if_t<is_floating_point_v<T>, T> min(T a, T b) {
  return isunordered(a, b) ? NAN : ::metal::min(b, a);
}
} // namespace lib
using namespace lib;
"""

# Both calls have two float arguments, so the library's min and max win over the source templates.
NESTED_FLOAT = (
    CONSTRAINED
    + """kernel void k(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
  out[tid] = min(4.0f, max(0.0f, x[tid]));
}
"""
)
# As LayerNorm spells it: int arguments, C-style casts and a nested call.
NESTED_INT = (
    CONSTRAINED
    + """kernel void k(constant int* sizes [[buffer(0)]], device int* out [[buffer(1)]],
              constant uint& base [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  out[tid] = min((int)4, max(0, (int)sizes[0] - (int)base));
}
"""
)
# As UnfoldBackward spells it: auto locals initialized by constrained calls of long arguments.
AUTO_LONG = (
    CONSTRAINED
    + """kernel void k(constant long* sizes [[buffer(0)]], device long* out [[buffer(1)]],
              constant uint4& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  auto step = p.z;
  const auto n = max(1L, (sizes[0] - p.y) / step + 1);
  const auto r = min(n - 1, long(tid) / step);
  out[tid] = r;
}
"""
)
# A mixed-sign call selects the integral template, whose result is the first argument's type.
NESTED_MIXED = (
    CONSTRAINED
    + """kernel void k(device int* out [[buffer(0)]], constant uint& n [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
  out[tid] = min(max(int(tid) - 8, n), 4);
}
"""
)
# The source declares no fabs or max, so the library calls are typed from their arguments.
LIBRARY_ARGUMENTS = """#include <metal_stdlib>
using namespace metal;
template <typename T>
enable_if_t<is_floating_point_v<T>, T> scaled(T a, T b) {
  return a * b;
}
template <typename T>
enable_if_t<is_integral_v<T>, T> scaled(T a, T b) {
  return a << b;
}
kernel void k(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
              device uint* bits [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  out[tid] = scaled(fabs(x[tid]), max(x[tid + 1], 0.5f));
  bits[tid] = scaled(popcount(bits[tid]), min(tid, 3u));
}
"""

SOURCES = [NESTED_FLOAT, NESTED_INT, AUTO_LONG, NESTED_MIXED, LIBRARY_ARGUMENTS]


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


@pytest.mark.parametrize("source", SOURCES)
def test_sources_compile_with_the_metal_compiler(tmp_path, source):
    _compile_metal(source, tmp_path)


# A marker result type shows which overload each call selects.
SELECTION = """#include <metal_stdlib>
using namespace metal;
namespace lib {
struct Template {};
template <typename T, typename U>
enable_if_t<is_integral_v<T> && is_integral_v<U>, Template> max(T a, U b) { return Template(); }
template <typename T, typename U>
enable_if_t<is_integral_v<T> && is_integral_v<U>, Template> min(T a, U b) { return Template(); }
template <typename T>
enable_if_t<is_floating_point_v<T>, Template> max(T a, T b) { return Template(); }
} // namespace lib
using namespace lib;
kernel void k(constant long* sizes [[buffer(0)]], device const float* x [[buffer(1)]],
              constant uint4& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  auto step = p.z;
  static_assert(is_same_v<decltype(max(1L, (sizes[0] - p.y) / step + 1)), long>, "");
  static_assert(is_same_v<decltype(max(0, (int)sizes[0] - (int)p.x)), int>, "");
  static_assert(is_same_v<decltype(max(0.0f, x[tid])), float>, "");
  static_assert(is_same_v<decltype(min(int(tid) - 8, p.x)), Template>, "");
}
"""


def test_the_metal_compiler_selects_the_library_overload_for_one_argument_type(
    tmp_path,
):
    _compile_metal(SELECTION, tmp_path)


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_nested_float_calls_select_the_library_overloads(tmp_path, backend):
    code = _translate(tmp_path, NESTED_FLOAT, backend)
    assert "isunordered" not in code
    assert "min(4.0, max(0.0, " in code


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_nested_int_calls_select_the_library_overloads(tmp_path, backend):
    code = _translate(tmp_path, NESTED_INT, backend)
    if backend != "vulkan":
        assert "min(int(4), max(0, " in code
        assert "max_int" not in code and "min_int" not in code


def test_auto_locals_take_the_long_result_type(tmp_path):
    code = _translate(tmp_path, AUTO_LONG, "directx")
    assert "const int64_t n = max(1ll, " in code
    assert "const int64_t r = min(" in code


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_nested_mixed_sign_call_selects_the_integral_template(tmp_path, backend):
    code = _translate(tmp_path, NESTED_MIXED, backend)
    # max(int, uint) is the template max<int, uint>, an int; min(int, int) is the library's.
    assert "max_int_uint(" in code
    assert "min(max_int_uint(" in code


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_library_call_arguments_select_a_constrained_overload(tmp_path, backend):
    code = _translate(tmp_path, LIBRARY_ARGUMENTS, backend)
    if backend != "vulkan":
        assert "scaled_float(" in code
        assert "scaled_uint(" in code


@pytest.mark.parametrize("source", [NESTED_FLOAT, NESTED_INT, LIBRARY_ARGUMENTS])
def test_metal_output_compiles(tmp_path, source):
    _compile_metal(_translate(tmp_path, source, "metal"), tmp_path)


TYPES = {"x": "float", "y": "float", "h": "half2", "i": "int", "u": "uint", "l": "long"}


@pytest.mark.parametrize(
    ("qualifiers", "name", "arguments", "expected"),
    [
        ([], "max", ["x", "y"], "float"),
        (["metal"], "fabs", ["x"], "float"),
        ([], "clamp", ["h", "h", "h"], "half2"),
        ([], "popcount", ["u"], "uint"),
        ([], "min", ["l", "l"], "long"),
        ([], "max", ["x", "i"], None),
        ([], "max", ["i", "u"], None),
        ([], "max", ["x"], None),
        ([], "popcount", ["x"], None),
        ([], "fabs", ["i"], None),
        ([], "absdiff", ["i", "i"], None),
        ([], "max", ["x", "unknown"], None),
        (["c10", "metal"], "max", ["x", "y"], None),
    ],
)
def test_library_call_result_type(qualifiers, name, arguments, expected):
    assert library_call_result_type(qualifiers, name, arguments, TYPES.get) == expected


def test_every_listed_library_function_returns_its_argument_type(tmp_path):
    lines = ["#include <metal_stdlib>", "using namespace metal;"]
    for name, (arity, types) in sorted(LIBRARY_SAME_TYPE_FUNCTIONS.items()):
        for spelling in sorted(types):
            arguments = ", ".join([f"{spelling}(1)"] * arity)
            lines.append(
                f"static_assert(is_same_v<decltype({name}({arguments})), {spelling}>, "
                f'"{name} {spelling}");'
            )
    _compile_metal("\n".join(lines) + "\n", tmp_path)
