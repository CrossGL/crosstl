"""A function object called only by a template that a member function instantiates.

``Loader<T, bits>::load`` calls ``expand<T, bits>``, whose body calls ``Decode<4, float>{}(w)``. Member lowering moved
``operator()`` out of ``Decode_4`` before ``expand`` was instantiated, so the call named a struct without it, and the
generic ``expand``, which nothing calls any more, was refused for its unselected ``if constexpr``.
"""

import pytest

import crosstl
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalConstexprBranchLoweringError

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <int bits, typename U = float>
struct Decode {
  U operator()(uint8_t x) thread { return U(x & ((1 << bits) - 1)); }
};
template <typename U, int bits>
inline void expand(uint8_t w, U scale, threadgroup U* out) {
  if constexpr (bits == 4) {
    out[0] = static_cast<U>(scale * %(four)s(w));
    out[1] = static_cast<U>(scale * %(four)s(w >> 4));
  } else {
    out[0] = static_cast<U>(scale * Decode<8, float>{}(w));
  }
}
template <typename T, int bits>
struct Loader {
  const device uint8_t* src;
  threadgroup T* dst;
  Loader(const device uint8_t* s, threadgroup T* d) : src(s), dst(d) {}
  void load(uint i) const { expand<T, bits>(src[i], T(2), dst); }
};
template <typename T, int bits>
kernel void go(device const uint8_t* in [[buffer(0)]], device T* out [[buffer(1)]],
               uint i [[thread_position_in_grid]]) {
  threadgroup T l[2];
  Loader<T, bits> loader(in, l);
  loader.load(i);
  out[i] = l[0]%(extra)s;
}
template [[host_name("go4")]] kernel void go<float, 4>(device const uint8_t*, device float*, uint);
template [[host_name("go8")]] kernel void go<float, 8>(device const uint8_t*, device float*, uint);
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "decode.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _body(output, name):
    start = output.index(f" {name}(")
    return output[start : output.index("\n}", start)]


@pytest.mark.parametrize("extra", ("", " + T(3) * Decode<4>{}(in[i])"))
@pytest.mark.parametrize("four", ("Decode<4, float>{}", "Decode<4, float>()"))
def test_late_template_calls_a_temporary_functor(tmp_path, four, extra):
    output = _translate(tmp_path, SOURCE % {"four": four, "extra": extra})
    four_bits = _body(output, "expand_float_4")
    eight_bits = _body(output, "expand_float_8")
    assert four_bits.count("Decode_4__operator_call__temporary(") == 2
    assert "Decode_8" not in four_bits
    assert eight_bits.count("Decode_8__operator_call__temporary(") == 1
    assert "Decode_4" not in eight_bits
    if extra:
        assert "Decode_4__operator_call__temporary(" in _body(output, "go8")


UNUSED_BRANCH = """#include <metal_stdlib>
using namespace metal;
template <int bits>
inline uint wide(uint value) {
  if constexpr (bits == 4) { return value; } else { return value + 1u; }
}
"""
ENTRY = """
kernel void go(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = %s; }
"""


def test_unused_template_with_an_unselected_branch_is_left_out(tmp_path):
    output = _translate(tmp_path, UNUSED_BRANCH + ENTRY % "i")
    assert "wide" not in output


def test_used_template_selects_the_branch_of_its_argument(tmp_path):
    output = _translate(tmp_path, UNUSED_BRANCH + ENTRY % "wide<4>(i)")
    assert "return value;" in output
    assert "value + 1u" not in output


def test_library_template_with_an_unselected_branch_is_refused(tmp_path):
    with pytest.raises(MetalConstexprBranchLoweringError, match="bits == 4"):
        _translate(tmp_path, UNUSED_BRANCH)
