"""Calls through a functor member whose structure still waits for a template call.

``Reducer<R, OP> reduce(shared)`` has the name of the function template ``reduce``, so the structures it uses keep their
members until that template has no calls left, while ``Loader``, which has a member of one of them, is lowered at once.
"""

import re

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct Pair { T most; float sum; };
template <typename T> struct Item { uint at; T value; };
template <typename OP, typename T> struct Operation {
  OP op;
  T operator()(T a, T b) { return op(a, b); }
};
template <typename OP, typename T> struct Operation<OP, Item<T>> {
  OP op;
  Item<T> operator()(Item<T> a, Item<T> b) { return op(a, b); }
  Item<T> operator()(Item<T> a, T b, uint at) { return this->operator()(a, Item<T>{at, b}); }
};
template <typename OP, typename T> struct Operation<OP, Pair<T>> {
  OP op;
  Pair<T> operator()(Pair<T> a, Pair<T> b) { return op(a, b); }
  Pair<T> operator()(Pair<T> a, T b) { return this->operator()(a, Pair<T>{b, 1.0f}); }
};
template <typename T> struct Join {
  static Pair<T> init() { return Pair<T>{T(0), 0.0f}; }
  Pair<T> operator()(Pair<T> a, Pair<T> b) { return Pair<T>{max(a.most, b.most), a.sum + b.sum}; }
};
template <typename T> struct Largest {
  static T init() { return T{0u, 0}; }
  template <typename V> V operator()(V a, V b) { return a.value > b.value ? a : b; }
};
struct Direct { uint operator()(uint i) const { return i; } };
template <typename T> struct holds_item { static constant constexpr bool value = false; };
template <typename T> struct holds_item<Item<T>> { static constant constexpr bool value = true; };
template <typename T, typename R, typename OP, typename Indexer, typename E = void> struct Loader;
template <typename T, typename R, typename OP, typename Indexer>
struct Loader<T, R, OP, Indexer, enable_if_t<!holds_item<R>::value>> {
  Operation<OP, R> operate;
  R operator()(R value, Indexer indexer, device const T *src, uint i) { return operate(value, src[indexer(i)]); }
};
template <typename T, typename R, typename OP, typename Indexer>
struct Loader<T, R, OP, Indexer, enable_if_t<holds_item<R>::value>> {
  Operation<OP, R> operate;
  R operator()(R value, Indexer indexer, device const T *src, uint i) { return operate(value, src[indexer(i)], i); }
};
template <typename R, typename OP> struct Reducer {
  Operation<OP, R> operate;
  threadgroup R *shared;
  Reducer(threadgroup R shared[4]) { this->shared = shared; }
  R operator()(R value, uint i) { shared[i] = value; return operate(value, shared[i + 1]); }
};
template <typename T, typename OP, typename Indexer>
void reduce(Indexer indexer, device const T *src, device uint *dst, threadgroup Item<T> shared[4], uint i) {
  using I = Item<T>;
  Loader<T, I, OP, Indexer> load;
  Reducer<I, OP> reduce(shared);
  auto value = load(OP::init(), indexer, src, i);
  I result = reduce(value, i);
  dst[i] = result.at;
}
template <typename T>
void join(device const T *src, device float *dst, threadgroup Pair<T> shared[4], uint i) {
  using Join = Join<T>;
  Direct indexer;
  Loader<T, Pair<T>, Join, Direct> load;
  Reducer<Pair<T>, Join> reduce(shared);
  Pair<T> value = load(Pair<T>{T(0), 0.0f}, indexer, src, i);
  dst[i] = reduce(value, i).sum;
}
kernel void largest(device const half *src [[buffer(0)]], device uint *dst [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Direct indexer;
  using I = Item<half>;
  threadgroup I shared[4];
  reduce<half, Largest<I>>(indexer, src, dst, shared, i);
}
kernel void joined(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  threadgroup Pair<half> shared[4];
  join<half>(src, dst, shared, i);
}
"""


def test_calls_through_the_members_become_functions(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE)
    text = re.sub(r"\s+", " ", crosstl.translate(str(path), backend="metal"))
    assert "kernel void largest(" in text
    assert "kernel void joined(" in text
    assert not re.search(r"\bself\.operate\(", text)
    assert re.search(
        r"Operation_Join_half_Pair_half__operator_call\w*\( ?self\.operate, value,",
        text,
    )
    # The index functor of the kept structure is called too.
    assert not re.search(r"\bindexer\(i\)", text)
