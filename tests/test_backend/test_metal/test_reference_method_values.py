"""Methods that return references: ``tile.at(i) = x``, ``matrix[1][0] += x`` and ``view[i]`` of a pointer.

CrossGL methods return values, so such a call is written as the object that it returns. The object of the call selects
the overload by its ``const`` and its address space, and a local reference binds what the method returned.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = (
    "kernel void main0(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],"
    " uint i [[thread_position_in_grid]])"
)
# Each program and what it leaves in ``out``, where ``in[k]`` is ``k + 5``.
CASES = {
    "bindings that change, escape and hide": (
        """
struct Pair {
  float a[2];
  thread float &operator[](int i) thread { return a[i]; }
  float operator[](int i) const thread { return a[i]; }
};
struct Tile {
  Pair val_frags[4];
  thread Pair &frag_at(short i, short j) thread { return val_frags[i * 2 + j]; }
  const thread Pair &frag_at(short i, short j) const thread { return val_frags[i * 2 + j]; }
};
struct Index {
  short row;
};
struct State {
  int value;
  thread int &element() thread { return value; }
};
void bump(thread short &v) { v += 1; }
struct Loop {
  Tile Ctile;
  void shadowed(short i, short j, device float *out) const thread {
    thread const auto &accum = Ctile.frag_at(i, j);
    {
      Pair accum = {{0.5f, 0.25f}};
      out[0] = accum[0];
    }
    out[1] = accum[1];
  }
  void escaped(short i, short j, device float *out) const thread {
    thread const auto &accum = Ctile.frag_at(i, j);
    thread const Pair *p = &accum;
    out[2] = (*p)[1];
  }
  void mutated(short i, short j, device float *out) const thread {
    thread const auto &accum = Ctile.frag_at(i, j);
    i += 1;
    out[3] = accum[0];
  }
  void aliased(short i, short j, device float *out) const thread {
    thread short &before = i;
    thread const auto &accum = Ctile.frag_at(i, j);
    thread short &index_alias = i;
    index_alias += 1;
    out[4] = accum[0];
    before = 0;
    out[5] = accum[1] + i;
  }
  void hidden(short i, short j, device float *out) const thread {
    thread const auto &accum = Ctile.frag_at(i, j);
    {
      short i = 0;
      out[6] = accum[0] + i;
    }
  }
  void member(short i, short j, device float *out) const thread {
    Index index = {i};
    thread const auto &accum = Ctile.frag_at(index.row, j);
    index.row += 1;
    out[7] = accum[0];
    index.row = 0;
    bump(i);
    out[8] = accum[1] + i;
  }
};
void touch(thread int &v) { v += 5; }
KERNEL {
  Loop loop;
  for (int k = 0; k < 8; k++) loop.Ctile.val_frags[k / 2][k % 2] = in[k];
  loop.shadowed(0, 1, out);
  loop.escaped(1, 0, out);
  loop.mutated(0, 1, out);
  loop.aliased(0, 1, out);
  loop.hidden(1, 1, out);
  loop.member(0, 1, out);
  State s = {3};
  thread int &r = s.element();
  r += 1;
  touch(s.element());
  out[9] = s.value;
  Tile tile = loop.Ctile;
  thread auto &frag = tile.frag_at(0, 0);
  Pair two = {{40.0f, 41.0f}};
  frag = two;
  out[10] = tile.val_frags[0][1];
  thread Pair *q = &frag;
  (*q)[0] = 9.0f;
  out[11] = tile.val_frags[0][0];
  {
    Tile tile = loop.Ctile;
    tile.val_frags[0][0] = 2.0f;
    frag[0] = 3.0f;
    out[12] = tile.val_frags[0][0];
  }
  out[13] = tile.val_frags[0][0];
}
""",
        [0.5, 8, 10, 7, 7, 8, 11, 7, 9, 9, 41, 9, 2, 3],
    ),
    "arguments evaluated once, and names that hide the object": (
        """
struct Tile {
  float2 val_frags[4];
  thread float2 &frag_at(short i, short j) thread { return val_frags[i * 2 + j]; }
  const thread float2 &frag_at(short i, short j) const thread { return val_frags[i * 2 + j]; }
};
struct FragmentOps {
  static void store(const thread float2 &fragment, device float *out) { out[0] = fragment.x; }
  template <typename P> static void load(thread float2 &dst, P src) {
    dst[0] = src[0];
    dst[1] = src[1];
  }
};
struct TileCarrier {
  thread Tile *tile;
};
struct Loop {
  Tile Ctile;
  void store(short i, short j, device float *out) thread {
    FragmentOps::store(Ctile.frag_at(i++, j), out);
    out[1] = i;
  }
  void load(device const float *src, short i, short j, device float *out) thread {
    FragmentOps::load(Ctile.frag_at(i--, j), &(src[4]));
    out[2] = Ctile.val_frags[3].y * 10.0f + i;
  }
  void once(short i, short j, device float *out) const thread {
    thread const auto &accum = Ctile.frag_at(i++, j);
    out[3] = accum[1] + accum[1] + i;
  }
};
void through(thread const TileCarrier &carrier, short i, device float *out) {
  thread const auto &accum = carrier.tile->frag_at(i, 1);
  out[4] = accum[0];
}
struct View {
  device float *values;
  View(device float *values_) : values(values_) {}
  device float &element(uint index) { return values[index]; }
};
struct Only {
  int value;
  const thread int &element() thread { return value; }
};
int inspect(thread Only &state) { return state.element(); }
KERNEL {
  Loop loop;
  for (int k = 0; k < 4; ++k) loop.Ctile.val_frags[k] = float2(in[k], in[k] * 2.0f);
  loop.store(0, 1, out);
  loop.load(in, 1, 1, out);
  loop.once(1, 0, out);
  TileCarrier carrier = {&loop.Ctile};
  through(carrier, 0, out);
  View view(out);
  view.element(5) = 1.5f;
  view.element(6) = view.element(5) + 1.0f;
  Only only = {7};
  out[7] = inspect(only);
  Tile tile = loop.Ctile;
  {
    thread auto &frag = tile.frag_at(0, 0);
    frag += 1.0f;
    out[8] = tile.val_frags[0][0];
    thread float2 *p = &frag;
    (*p)[1] = 3.0f;
    out[9] = tile.val_frags[0][1];
    {
      Tile tile;
      tile.val_frags[0] = float2(2.0f);
      frag[0] = 4.0f;
      out[10] = tile.val_frags[0][0];
    }
    out[11] = tile.val_frags[0][0];
  }
}
""",
        [6, 1, 100, 30, 6, 1.5, 2.5, 7, 6, 3, 2, 4],
    ),
    "const and other objects": (
        """
struct Pair {
  float a[2];
  float bias;
  thread float &at(int i) thread { return a[i]; }
  float at(int i) const thread { return a[i] + bias; }
  float both() const thread { return at(0) + at(1); }
  void put(int i, float x) thread { at(i) = x; }
  float take(int i) thread { return at(i); }
  float which() thread { return 1.0f; }
  float which() const thread { return 2.0f; }
  float ask() thread { return which(); }
  float ask() const thread { return which() + 10.0f; }
  float same() const thread { return which(); }
};
struct Box {
  Pair v[2];
  Pair p;
};
float total(thread const Pair &p) { return p.at(0) + p.at(1); }
float whichof(thread const Pair &p) { return p.which(); }
float whichof2(thread Pair &p) { return p.which(); }
KERNEL {
  Pair p;
  p.bias = 100.0f;
  p.at(0) = in[0];
  p.at(1) = in[1];
  out[0] = p.at(1);
  out[1] = total(p);
  out[2] = p.both();
  p.put(0, 9.0f);
  out[3] = p.take(0);
  out[4] = whichof(p);
  out[5] = whichof2(p);
  out[6] = p.ask();
  const Pair k = p;
  out[7] = k.ask();
  out[8] = p.same();
  out[9] = k.at(0);
  Box b;
  b.p = p;
  b.v[1] = p;
  const Box c = b;
  const thread Box &r = b;
  out[10] = b.p.at(0);
  out[11] = c.p.at(0);
  out[12] = r.p.at(0);
  out[13] = r.v[1].at(0);
  out[14] = b.v[1].at(0);
  out[15] = c.v[1].at(1);
}
""",
        [6, 211, 211, 9, 2, 1, 1, 12, 2, 109, 9, 109, 109, 109, 9, 106],
    ),
    "a method for each address space": (
        """
struct Row {
  float a[2];
  thread float &at(int i) thread { return a[i]; }
  const thread float &at(int i) const thread { return a[i]; }
  device float &at(int i) device { return a[i]; }
  const device float &at(int i) const device { return a[i]; }
  constant float &at(int i) const constant { return a[i]; }
};
struct One {
  float a[2];
  const thread float &get(int i) const { return a[i]; }
  const device float &get(int i) const device { return a[i]; }
};
constant Row table = {{7.0f, 8.0f}};
float two(constant Row &r) { return r.at(0) + r.at(1); }
kernel void main0(device const Row *in [[buffer(0)]], device float *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  Row r;
  r.at(0) = in[0].at(1);
  r.at(1) = in->at(0);
  out[0] = r.at(0);
  out[1] = r.at(1);
  const thread Row &c = r;
  out[2] = c.at(1);
  device Row *o = (device Row *)out;
  o[2].at(0) = 40.0f;
  o[2].at(1) = o[2].at(0) + 1.0f;
  out[6] = table.at(1);
  out[7] = two(table);
  One n;
  n.a[0] = 3.0f;
  n.a[1] = 4.0f;
  out[8] = n.get(0) + n.get(1);
}
""",
        [6, 5, 5, 0, 40, 41, 8, 15, 7],
    ),
    "through pointers": (
        """
struct Pair {
  float a[2];
  thread float &at(int i) thread { return a[i]; }
  float sum() const thread { return a[0] + a[1]; }
};
struct Box {
  Pair v[2];
};
float viaptr(thread Pair *q, int i) {
  q->at(i) += 1.0f;
  return q->at(i);
}
KERNEL {
  Pair p;
  p.a[0] = in[0];
  p.a[1] = in[1];
  Box b;
  b.v[0] = p;
  b.v[1] = p;
  thread Pair *r = &p;
  r->at(0) = 50.0f;
  out[0] = p.a[0];
  thread Pair *q = &b.v[0];
  q->at(1) = 1.0f;
  out[1] = b.v[0].a[1];
  out[2] = q->sum();
  (*q).at(1) = 2.0f;
  out[3] = b.v[0].at(1);
  out[4] = (*q).sum();
  out[5] = viaptr(&b.v[1], 0);
  out[6] = b.v[1].at(0);
  out[7] = (*r).at(0);
}
""",
        [50, 1, 6, 2, 7, 6, 6, 50],
    ),
    "deduced types": (
        """
struct Pair {
  float a[2];
  thread float &at(int i) thread { return a[i]; }
  float at(int i) const thread { return a[i] + 100.0f; }
  float sum() const thread { return a[0] + a[1]; }
};
struct Box {
  Pair v[2];
  Pair p;
};
Pair make(float x) {
  Pair p;
  p.a[0] = x;
  p.a[1] = x + 1.0f;
  return p;
}
KERNEL {
  Pair p;
  p.a[0] = in[0];
  p.a[1] = in[1];
  Box b;
  b.v[0] = p;
  b.v[1] = p;
  b.p = p;
  auto x = b.v[1];
  x.at(0) = 9.0f;
  out[0] = x.at(0);
  out[1] = b.v[1].at(0);
  auto y = p;
  y.at(1) += 1.0f;
  out[2] = y.at(1);
  const auto z = b.p;
  out[3] = z.at(1);
  thread auto &r = b.p;
  r.at(0) = 3.0f;
  out[4] = b.p.at(0);
  const thread auto &c = b.v[0];
  out[5] = c.at(0);
  auto m = make(2.0f);
  out[6] = m.at(1);
  out[7] = m.sum();
  auto k = Pair{{1.0f, 2.0f}};
  k.at(0) = 7.0f;
  out[8] = k.sum();
}
""",
        [9, 5, 7, 106, 3, 105, 3, 5, 9],
    ),
    "subscripts of elements": (
        """
struct Pair {
  float a[2];
  thread float &operator[](int i) thread { return a[i]; }
  float operator[](int i) const thread { return a[i]; }
};
struct Box {
  Pair v[2];
};
float total(thread const Pair &p) { return p[0] + p[1]; }
KERNEL {
  Pair p;
  p[0] = in[0];
  p[1] = in[1];
  out[0] = p[1];
  p[0] += 2.0f;
  out[1] = total(p);
  Box b;
  b.v[0] = p;
  b.v[1][0] = 3.0f;
  b.v[1][1] = 4.0f;
  out[2] = b.v[1][1];
  out[3] = b.v[0][0];
  thread Pair &r = b.v[1];
  r[0] = 8.0f;
  out[4] = b.v[1][0];
  out[5] = r[1];
  const thread Pair &c = b.v[1];
  out[6] = c[0];
  const thread auto &d = b.v[1];
  out[7] = d[0];
  thread Pair *q = &b.v[0];
  out[8] = (*q)[1];
  (*q)[1] = 1.0f;
  out[9] = b.v[0][1];
}
""",
        [6, 13, 4, 7, 8, 4, 8, 8, 6, 1],
    ),
    "subscripts of subscripts": (
        """
struct Row {
  float a[3];
  thread float &operator[](int i) thread { return a[i]; }
  const thread float &operator[](int i) const thread { return a[i]; }
};
struct Mat {
  Row rows[2];
  thread Row &operator[](int i) thread { return rows[i]; }
  const thread Row &operator[](int i) const thread { return rows[i]; }
  float trace() const thread { return rows[0][0] + rows[1][1]; }
  void bump(int i) thread {
    rows[i][i] += 1.0f;
    (*this)[0][1] = 9.0f;
    this->rows[1][2] = 8.0f;
  }
};
struct Pack {
  Mat m;
  Mat many[2];
};
float sum(thread const Mat &m) { return m[0][0] + m[0][1] + m[1][2]; }
void set(thread Mat *m, int i, float v) {
  (*m)[i][0] = v;
  m->rows[i][1] = v + 1.0f;
}
KERNEL {
  Mat m;
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 3; c++) m[r][c] = in[r * 3 + c];
  out[0] = m[1][0];
  out[1] = m.trace();
  m.bump(1);
  out[2] = sum(m);
  out[3] = m[1][1];
  m[0] = m[1];
  out[4] = m[0][2];
  m[1][int(m[0][2]) - 6] *= 2.0f;
  out[5] = m[1][2];
  Pack p;
  p.m = m;
  p.many[1] = m;
  p.many[1][0][2] = 77.0f;
  out[6] = p.many[1][0][2] + p.m[0][2];
  set(&p.many[1], 1, 3.0f);
  out[7] = p.many[1][1][0];
  out[8] = p.many[1][1][1];
  thread Row &r = m[1];
  r[0] = 5.5f;
  out[9] = m[1][0];
  const thread auto &k = p.many[1][0];
  out[10] = k[2];
  auto copy = m[1];
  copy[0] = 1.0f;
  out[11] = m[1][0] + copy[0];
}
""",
        [8, 14, 22, 10, 8, 16, 85, 3, 4, 5.5, 77, 6.5],
    ),
    "arguments with effects": (
        """
struct Buf {
  float a[6];
  int n;
  thread float &operator[](int i) thread { return a[i]; }
  float operator[](int i) const thread { return a[i] * 10.0f; }
  thread float &at(int i, int j) thread { return a[i * 2 + j]; }
  void push(float x) thread { a[n++] = x; }
  int next() thread { return n++; }
  int size() const thread { return n; }
  thread float &last() thread { return a[n - 1]; }
};
float read(thread const Buf &b, int i) { return b[i]; }
KERNEL {
  Buf b;
  b.n = 0;
  int k = 0;
  b[k++] = in[0];
  b[k++] = in[1];
  out[0] = b[0];
  out[1] = b[1];
  out[2] = float(k);
  b.n = 2;
  b.push(1.0f);
  b.last() += 0.5f;
  out[3] = b[2];
  out[4] = b[b.size() - 1];
  b[b.next()] = 4.0f;
  out[5] = b[3];
  out[6] = float(b.n);
  b.at(min(2, 9), k++ - 2) = 6.0f;
  out[7] = b[4];
  out[8] = float(k);
  b[clamp(k, 0, 1)] *= 2.0f;
  out[9] = b[1];
  out[10] = read(b, 1);
  float t = b[0];
  b[0] = b[1];
  b[1] = t;
  out[11] = b[0] - b[1];
}
""",
        [5, 6, 2, 1.5, 1.5, 4, 4, 6, 3, 12, 120, 7],
    ),
    "templates and pointer members": (
        """
template <typename T, int N> struct Vec {
  T a[N];
  thread T &operator[](int i) thread { return a[i]; }
  const thread T &operator[](int i) const thread { return a[i]; }
  T dot(thread const Vec<T, N> &o) const thread {
    T s = T(0);
    for (int i = 0; i < N; i++) s += (*this)[i] * o[i];
    return s;
  }
};
template <typename T, int R, int C> struct Mat {
  Vec<T, C> rows[R];
  thread Vec<T, C> &operator[](int i) thread { return rows[i]; }
  const thread Vec<T, C> &operator[](int i) const thread { return rows[i]; }
};
template <typename T, int N> T norm1(thread const Vec<T, N> &v) {
  T s = T(0);
  for (int i = 0; i < N; i++) s += v[i] < T(0) ? -v[i] : v[i];
  return s;
}
template <typename T, int R, int C> Vec<T, R> mul(thread const Mat<T, R, C> &m, thread const Vec<T, C> &v) {
  Vec<T, R> r;
  for (int i = 0; i < R; i++) r[i] = m[i].dot(v);
  return r;
}
struct View {
  device float *p;
  int stride;
  device float &operator[](int i) const { return p[i * stride]; }
  device float &at(int i, int j) const { return p[i * stride + j]; }
};
struct In {
  device const float *p;
  float operator[](int i) const { return p[i]; }
};
KERNEL {
  In src = {in};
  Vec<float, 3> v;
  for (int k = 0; k < 3; k++) v[k] = src[k];
  Mat<float, 2, 3> m;
  for (int r = 0; r < 2; r++)
    for (int c = 0; c < 3; c++) m[r][c] = float(r + c);
  Vec<float, 2> w = mul(m, v);
  out[0] = w[0];
  out[1] = w[1];
  v[1] = -v[1];
  out[2] = norm1(v);
  m[1] = v;
  out[3] = m[1][1];
  out[4] = m[1].dot(v);
  View view = {out, 2};
  view[3] = 1.5f;
  view.at(3, 1) = 2.5f;
  view[4] = view[3] + 1.0f;
}
""",
        [20, 38, 18, -6, 110, 0, 1.5, 2.5, 2.5],
    ),
    "pointer members set by a constructor": (
        """
struct Cell {
  float x;
  float y;
};
struct View {
  device float *p;
  int stride;
  View(device float *q, int s) : p(q), stride(s) {}
  device float &operator[](int i) const { return *(p + i * stride); }
  device float &first() const { return *p; }
  View shifted(int n) const { return View(p + n, stride); }
};
struct Items {
  device Cell *cells;
  device Cell &at(int i) const { return cells[i]; }
  device float &y(int i) const { return cells[i].y; }
};
struct Group {
  threadgroup float *t;
  int n;
  threadgroup float &back(int i) const { return t[n - 1 - i]; }
};
void fill(View v, int n) {
  for (int i = 0; i < n; i++) v[i] = float(i) + 1.0f;
}
void scale(thread const View &v, float s) { v[1] *= s; }
void twice(device float &x) { x *= 2.0f; }
KERNEL {
  threadgroup float shared[4];
  View view(out, 2);
  fill(view, 3);
  scale(view, 10.0f);
  view.first() += 0.5f;
  twice(view[2]);
  View odd = view.shifted(1);
  odd[0] = 7.0f;
  device float &r = odd[1];
  r = 8.0f;
  r += view[0];
  Items items = {(device Cell *)(out + 6)};
  items.at(0).x = 3.0f;
  items.y(0) = 4.0f;
  items.at(1) = items.at(0);
  items.at(1).y += in[0];
  Group g = {shared, 4};
  for (int k = 0; k < 4; k++) g.back(k) = float(k);
  out[5] = shared[0] * 10.0f + shared[3];
}
""",
        [1.5, 7, 20, 9.5, 6, 30, 3, 4, 3, 9],
    ),
    "pointer members used outside": (
        """
struct View {
  device float *p;
  int stride;
  View(device float *q, int s) : p(q), stride(s) {}
  float get(int i) const { return p[i * stride]; }
  void put(int i, float x) const { p[i * stride] = x; }
};
struct RefView {
  device float *p;
  int stride;
  RefView(device float *q, int s) : p(q), stride(s) {}
  device float &at(int i) const { return p[i * stride]; }
};
KERNEL {
  View view(out, 2);
  view.put(1, 3.0f);
  out[1] = view.get(1);
  view.p[2] += 1.0f;
  RefView r(out, 1);
  r.at(3) = 5.0f;
  r.at(3) += 1.0f;
  out[4] = r.at(3) + 1.0f;
  device float &e = r.at(5);
  e = 9.0f;
}
""",
        [0, 3, 4, 6, 7, 9],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_values(tmp_path, target, case):
    source, expected = CASES[case]
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + source.replace(
        "KERNEL", KERNEL
    )
    buffers = [("f", [k + 5 for k in range(16)]), ("f", [0] * len(expected))]
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert values[1] == pytest.approx(expected)
