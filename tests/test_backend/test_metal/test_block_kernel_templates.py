"""Kernels built like MLX's quantized matrix products, reduced to what each of them needs.

A kernel makes loader objects and a block object through aliases of class templates, passes them to a function template
with some of its arguments written, and the block's member function calls a function template of its own namespace.
"""

import re

import pytest

import crosstl
from crosstl.translator.semantics.static_assertions import (
    StaticAssertionFailedError,
    StaticAssertionUnresolvedError,
)

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

LOOP = """
namespace lib { namespace steel {
template <typename T, int N> struct Loader {
  const device T* src;
  threadgroup T* dst;
  Loader(const device T* s, threadgroup T* d) : src(s), dst(d) {}
  void load() const { for (int i = 0; i < N; i++) dst[i] = src[i]; }
  void next() { src += N; }
};
template <typename T, int N> struct Tile {
  T values[N];
  thread T& at(int i) { return values[i]; }
  void clear() { for (int i = 0; i < N; i++) { values[i] = T(0); } }
};
template <typename T, int N>
METAL_FUNC void tile_add(thread Tile<T, N>& to, thread Tile<T, N>& from) {
  for (int i = 0; i < N; i++) { to.at(i) += from.at(i); }
}
template <typename T, int N> struct Block {
  Tile<T, N> sum;
  Tile<T, N> step;
  void run(const threadgroup T* rows) {
    for (int i = 0; i < N; i++) { step.at(i) = rows[i]; }
    tile_add(sum, step);
  }
};
} }
template <bool with_next, bool skip, typename T, typename loader_t, typename block_t>
METAL_FUNC void loop(threadgroup T* rows, thread loader_t& loader, thread block_t& block, const int n) {
  for (int k = 0; k < n; k++) {
    if (skip) { loader.next(); }
    loader.load();
    block.run(rows);
    if (with_next) { loader.next(); }
  }
}
template <typename T, int N>
kernel void k(const device T* x [[buffer(0)]], device T* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  using loader_t = lib::steel::Loader<T, N>;
  using block_t = lib::steel::Block<T, N>;
  threadgroup T rows[N];
  thread loader_t loader(x, rows);
  thread block_t block;
  block.sum.clear();
  loop<true, false>(rows, loader, block, 4);
  y[i] = block.sum.at(1);
}
template [[host_name("kf")]] kernel void k<float, 4>(const device float*, device float*, uint);
"""

DECODE = """
constexpr short per_byte(int bits) { return 8 / bits; }
template <typename U, int N, int bits, typename W>
inline void decode(const device uint8_t* w, U scale, W out) {
  static_assert(bits == 2 || bits == 4, "bits");
  for (int i = 0; i < N; i++) { out[i] = scale * U(w[i]); }
}
struct Reader { threadgroup float* dst; const device uint8_t* src; };
static void fill(thread const Reader& self) {
  for (int i = 0; i < 2; i++) { decode<float, 2, 4>(self.src + i, 2.0f, self.dst + i * (per_byte(4))); }
}
kernel void k(const device uint8_t* a [[buffer(0)]], device float* o [[buffer(1)]],
              threadgroup float* t [[threadgroup(0)]], uint i [[thread_position_in_grid]]) {
  Reader reader{t, a};
  fill(reader);
  float x[4];
  decode<float, 2, 4>(a + i, 2.0f, x);
  decode<float, 2, 4>(a + i, 3.0f, o + i);
  o[i] = t[i] + x[0];
}
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_objects_passed_beside_written_template_arguments_keep_their_members(tmp_path):
    output = _translate(tmp_path, LOOP)

    # Nothing is left of the member calls, and each function that replaces one is defined.
    assert not re.search(r"\b(?:loader|block|to|from)\.\w+\(", output)
    for name in ("Loader_float_4__load", "Loader_float_4__next", "Block_float_4__run"):
        assert re.search(rf"\bvoid {name}\([^;]*\) \{{", output), name


def test_a_lowered_member_finds_the_functions_of_its_namespace(tmp_path):
    output = _translate(tmp_path, LOOP)

    assert re.search(r"\bvoid tile_add_float_4\w*\([^;]*\) \{", output)
    assert re.search(r"tile_add_float_4\w*\(self\.sum, self\.step\);", output)
    assert "to.values[i]" in output or "__at" in output


@pytest.mark.parametrize("backend", ("directx", "vulkan"))
def test_block_kernels_translate_for_other_targets(tmp_path, backend):
    assert _translate(tmp_path, LOOP, backend)


def test_an_open_pointer_parameter_takes_the_memory_of_each_argument(tmp_path):
    output = _translate(tmp_path, DECODE)

    for space in ("threadgroup", "thread", "device"):
        assert re.search(
            rf"void decode_float_2_4_{space}_float\([^;]*, {space} float\* \w+\) \{{",
            output,
        ), space
    assert "decode_float_2_4_threadgroup_float(self.src + i, 2.0, self.dst" in output


def test_a_constant_of_the_caller_is_a_template_argument(tmp_path):
    source = DECODE.replace(
        "  decode<float, 2, 4>(a + i, 2.0f, x);",
        "  constexpr int half_size = 4 / 2;\n  decode<float, half_size, 4>(a + i, 2.0f, x);",
    )
    output = _translate(tmp_path, source)

    assert "    decode_float_2_4_thread_float(a + i, 2.0, x);" in output


def test_assertions_of_an_unused_function_template_are_not_checked(tmp_path):
    unused = (
        'template <typename T, int bits> T unused(T x) { static_assert(bits == 2, "two"); return x; }\n'
        "kernel void k(device float* o [[buffer(0)]]) { o[0] = 1.0f; }\n"
    )
    assert "static_assert" not in _translate(tmp_path, unused)


def test_assertions_of_a_used_function_template_are_checked(tmp_path):
    with pytest.raises((StaticAssertionFailedError, StaticAssertionUnresolvedError)):
        _translate(tmp_path, DECODE.replace("2, 4>", "2, 3>"))


def test_an_independent_assertion_of_an_unused_function_is_still_checked(tmp_path):
    unused = (
        'template <typename T, int bits> T unused(T x) { static_assert(1 == 2, "never"); return x; }\n'
        "kernel void k(device float* o [[buffer(0)]]) { o[0] = 1.0f; }\n"
    )
    with pytest.raises(StaticAssertionFailedError):
        _translate(tmp_path, unused)
