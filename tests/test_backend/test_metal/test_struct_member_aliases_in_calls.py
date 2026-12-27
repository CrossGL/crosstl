"""Metal calls whose owner or argument types are named through the type aliases of structures."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# An overload that only the alias in another structure tells apart, as in MLX's matrix tiles.
OVERLOADS = HEADER + """
struct Frag {
  typedef vec<float, 2> frag_type;
  typedef matrix<float, 2, 2> mat_type;
  static void add(thread frag_type& d, thread frag_type& a) { d += a; }
  static void add(thread mat_type& d, thread mat_type& a) { d = d + a; }
};
struct Tile { typedef typename Frag::frag_type frag_type; frag_type frags[2]; };
void add_tiles(thread Tile& d, thread Tile& a) {
  for (int i = 0; i < 2; i++) { Frag::add(d.frags[i], a.frags[i]); }
}
kernel void first(const device float* p [[buffer(0)]], device float* o [[buffer(1)]]) {
  Tile a;
  Tile b;
  for (int i = 0; i < 2; i++) {
    a.frags[i] = float2(p[2 * i], p[2 * i + 1]);
    b.frags[i] = float2(p[i], p[i + 1]);
  }
  add_tiles(a, b);
  for (int i = 0; i < 2; i++) { o[2 * i] = a.frags[i].x; o[2 * i + 1] = a.frags[i].y; }
}
"""

# The owner of the function is an alias in a structure without functions, at the template's own arguments.
ALIASED_OWNER = HEADER + """
template <typename T, int N>
struct Frag {
  typedef vec<T, N> frag_type;
  static void add(thread frag_type& d, thread frag_type& a) { d += a; }
};
template <typename T, int R>
struct Tile {
  using Frag_t = Frag<T, 2>;
  typedef typename Frag_t::frag_type frag_type;
  frag_type frags[R];
};
template <typename T, int R>
void add_tiles(thread Tile<T, R>& d, thread Tile<T, R>& a) {
  for (int i = 0; i < R; i++) { Tile<T, R>::Frag_t::add(d.frags[i], a.frags[i]); }
}
template <typename T, int R>
struct Op {
  Tile<T, R> total;
  Tile<T, R> part;
  void step(const device T* p) thread {
    for (int i = 0; i < R; i++) {
      total.frags[i] = vec<T, 2>(p[2 * i], p[2 * i + 1]);
      part.frags[i] = vec<T, 2>(p[i], p[i + 1]);
    }
    CALL(total, part);
  }
};
template <typename T, int R>
[[kernel]] void first(const device T* p [[buffer(0)]], device T* o [[buffer(1)]]) {
  Op<T, R> op;
  op.step(p);
  for (int i = 0; i < R; i++) { o[2 * i] = op.total.frags[i].x; o[2 * i + 1] = op.total.frags[i].y; }
}
template [[host_name("first")]] [[kernel]] decltype(first<float, 2>) first<float, 2>;
"""

SOURCES = {
    "overload": OVERLOADS,
    "deduced": ALIASED_OWNER.replace("CALL", "add_tiles"),
    "explicit": ALIASED_OWNER.replace("CALL", "add_tiles<T, R>"),
}


@pytest.mark.parametrize("form", SOURCES)
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_values(tmp_path, target, form):
    buffers = [("f", [1.0, 2.0, 4.0, 8.0]), ("f", [0.0] * 4)]
    values = kernel_values(tmp_path, SOURCES[form], target, buffers, 1)
    assert values[1] == [2.0, 4.0, 6.0, 12.0]


@pytest.mark.parametrize("form", SOURCES)
def test_metal_output_calls_the_function(tmp_path, form):
    path = tmp_path / "tiles.metal"
    path.write_text(SOURCES[form], encoding="utf-8")
    output = crosstl.translate(str(path), "metal")
    assert re.search(r"Frag\w*__add\w*\(d\.frags\[i\], a\.frags\[i\]\)", output)


def test_a_refused_overload_that_no_call_can_mean_is_left_out(tmp_path):
    path = tmp_path / "adjust.metal"
    path.write_text(
        HEADER + """
template <typename T>
void adjust(const device T*& x, constant int& n) { x += n; }
template <bool G, typename T>
void adjust(const device T*& x, constant int& n, uint more) {
  if constexpr (G) { x += more; }
  x += n;
}
template <typename T>
[[kernel]] void first(const device T* x [[buffer(0)]], device T* y [[buffer(1)]], constant int& n [[buffer(2)]]) {
  if (n > 0) { adjust(x, n); }
  y[0] = x[0];
}
template [[host_name("first")]] [[kernel]] decltype(first<float>) first<float>;
""",
        encoding="utf-8",
    )
    output = crosstl.translate(str(path), "metal")
    assert output.count("adjust") == 2
    assert "more" not in output
