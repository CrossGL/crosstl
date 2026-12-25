"""Structures inside other structures of CUDA and HIP programs.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

LANGUAGES = (".cu", ".hip")

PROGRAM = """
struct Tree {
  typedef float key_type;
  static constexpr int kSlots = 3;
  enum Kind { Leaf = 4, Branch = 9 };
  struct Node {
    key_type key; int next[kSlots];
    __device__ Node() : key(0.5f) { for (int i = 0; i < kSlots; ++i) next[i] = Leaf + i; }
    __device__ Node(key_type k, int n) : key(k) { for (int i = 0; i < kSlots; ++i) next[i] = n; }
    __device__ int sum() const { int s = 0; for (int i = 0; i < kSlots; ++i) s += next[i]; return s; }
    struct Deep { int d; __device__ int more() const; } deep;
  };
  Node nodes[2]; int count;
  __device__ Node& at(int i) { return nodes[i]; }
  __device__ Node pick(int i) const;
};
__device__ int Tree::Node::Deep::more() const { return d + 1; }
__device__ Tree::Node Tree::pick(int i) const { Node n = nodes[i]; return n; }
struct Forest : Tree { Node extra; __device__ float total() const { return extra.key + nodes[1].key; } };
template <typename T, int N>
struct Queue {
  struct Item { T value; int age; __device__ Item(T v) : value(v), age(N) {} __device__ Item() : value(T(0)), age(1) {} };
  Item items[N];
  __device__ Item front() const { return items[0]; }
  __device__ void put(int i, T v) { items[i] = Item(v); }
};
template <typename T> __device__ int age_of(const typename Queue<T, 2>::Item& item) { return item.age; }
__global__ void k(float* o) {
  Tree t; t.nodes[1] = Tree::Node(2.5f, 7); t.nodes[1].deep.d = 5;
  o[0] = t.nodes[0].key; o[1] = t.nodes[0].sum(); o[2] = t.pick(1).sum(); o[3] = t.nodes[1].deep.more();
  Forest f; f.extra.key = 3.0f; f.nodes[1].key = 4.0f; o[4] = f.total();
  Queue<float, 2> q; q.put(0, 1.25f); Queue<float, 2>::Item item = q.front(); o[5] = item.value; o[6] = item.age; o[7] = q.items[1].age;
  Forest::Node other(1.0f, 2); o[8] = other.sum(); o[9] = age_of<float>(item) + Tree::Branch;
  Tree::Node::Deep deep; deep.d = 8; o[10] = deep.more();
}
"""


def crossgl(tmp_path, source, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", LANGUAGES)
@pytest.mark.parametrize("target", ("opengl", "vulkan", "wgsl", "directx"))
def test_values_equal_cpp(tmp_path, target, suffix):
    values = kernel_values(
        tmp_path, PROGRAM, target, [("f", [0.0] * 11)], 1, suffix=suffix
    )
    assert list(values[0]) == [0.5, 15, 21, 6, 7, 1.25, 2, 1, 6, 11, 9]


def test_an_inner_structure_is_declared_first(tmp_path):
    source = """
    struct Tree { struct Node { float key; }; Node root; };
    __global__ void k(float* o) { Tree::Node n; n.key = 2.0f; o[0] = n.key; }
    """
    output = crossgl(tmp_path, source, ".cu")
    assert output.index("struct Tree_Node {") < output.index("struct Tree {")
    assert "Tree_Node root;" in output
    assert "var n: Tree_Node;" in output


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_a_name_that_the_program_has_is_not_taken(tmp_path, suffix):
    source = """
    struct A_B { int x; };
    struct A { struct B { int y; __device__ int get() const { return y; } } b; };
    __global__ void k(int* o) { A a; a.b.y = 1; A_B c; c.x = 2; o[0] = a.b.get() + c.x; }
    """
    output = crossgl(tmp_path, source, suffix)
    assert "struct A_B {" in output
    assert "struct A_B_ {" in output


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
def test_a_member_of_a_structure_without_a_name(tmp_path, target, suffix):
    source = """
struct S { struct { float4 value; int n; } payload; struct { float a, b; }; };
__global__ void k(float* o) {
  S s; s.payload.value = make_float4(1, 2, 3, 4); s.payload.n = 5; s.a = 6; s.b = 7;
  o[0] = s.payload.value.y + s.payload.n; o[1] = s.a * s.b;
}
"""
    values = kernel_values(
        tmp_path, source, target, [("f", [0.0] * 2)], 1, suffix=suffix
    )
    assert list(values[0]) == [7, 42]
