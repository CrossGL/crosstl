"""Constants that a Metal template reads from its type: ``numeric_limits<T>::digits`` and ``is_wide_v<T>``."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
namespace ops { template <typename T> constexpr constant bool is_wide_v = sizeof(T) > 2; }
template <typename T, typename U> inline T fraction(const T x, thread U& bits) {
  constexpr int MANTISSA = numeric_limits<T>::digits - 1;
  bits = U(MANTISSA);
  return ops::is_wide_v<T> ? x : x * T(2);
}
template <typename T> kernel void run(device T* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  ushort bits; T value = fraction<T, ushort>(d[i], bits); d[i] = value + T(bits);
}
template [[host_name("run_float")]] kernel void run<float>(device float*, uint);
template [[host_name("run_half")]] kernel void run<half>(device half*, uint);
"""
LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv", "wgsl": "wgsl"}


@pytest.mark.parametrize("entry, digits", [("run_float", 24), ("run_half", 11)])
@pytest.mark.parametrize("target", LANGUAGES)
def test_an_instance_gets_the_constants_of_its_type(tmp_path, target, entry, digits):
    path = tmp_path / "constants.metal"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate_entries(str(path), target, [entry], format_output=False)
    code = code[entry]
    assert "numeric_limits" not in code and "is_wide_v" not in code
    if target != "vulkan":
        assert f"({digits} - 1)" in code
    if validators.available(LANGUAGES[target]):
        assert validators.validate(LANGUAGES[target], code).accepted
