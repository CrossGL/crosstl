"""Functions that return a pointer into a buffer or null, and pointers that walk a buffer until they are null."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
NODES = [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])]
FOLLOWING = [("i", [1, 2, -1, 0])]
MORE = [("f", [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0])]

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Node { float key; float v; };
"""
KERNEL = """
kernel void run(device float* out [[buffer(0)]], const device Node* nodes [[buffer(1)]],
                const device int* next [[buffer(2)]], const device Node* more [[buffer(3)]],
                device Node* put [[buffer(4)]]) {
    int count = next[0] + 3;
"""
FIND = """
static const device Node* find(const device Node* nodes, int n, float key) {
    for (int i = 0; i < n; i++) if (nodes[i].key == key) return &nodes[i];
    return nullptr;
}
"""
FIND_IN_TWO = """
static const device Node* find(const device Node* a, const device Node* b, int n, float key) {
    for (int i = 0; i < n; i++) {
        if (a[i].key == key) return a + i;
        if (b[i].key == key) return b + i;
    }
    return nullptr;
}
"""
WALK = """
static const device Node* find(const device Node* n, const device Node* end, float key) {
    while (n != end) { if (n->key == key) return n; ++n; }
    return nullptr;
}
"""
LISTS = """
static const device Node* following(const device Node* nodes, const device int* next, int i) {
    return next[i] < 0 ? nullptr : nodes + next[i];
}
static const device Node* last(const device Node* nodes, const device int* next, int i) {
    const device Node* found = nullptr;
    while (i >= 0) { found = &nodes[i]; i = next[i]; }
    return found;
}
"""
EITHER = """
static const device Node* either(const device Node* nodes, int n, float a, float b) {
    const device Node* x = find(nodes, n, a);
    if (x) return x;
    return find(nodes, n, b);
}
static float value(const device Node* n, float other) { return n ? n->v : other; }
"""
SLOT = """
static device Node* slot(device Node* nodes, int n, float key) {
    for (int i = 0; i < n; i++) if (nodes[i].key == 0) { nodes[i].key = key; return nodes + i; }
    return nullptr;
}
"""
LARGEST = """
static thread float* largest(thread float* v, int n, float above) {
    thread float* best = nullptr;
    for (int i = 0; i < n; i++) if (v[i] > above) { best = v + i; above = v[i]; }
    return best;
}
static threadgroup float* same(threadgroup float* v, int n, float x) {
    for (int i = 0; i < n; i++) if (v[i] == x) return v + i;
    return nullptr;
}
"""
TABLE = """
struct Table {
    const device Node* nodes;
    int n;
    const device Node* find(float key) const {
        for (int i = 0; i < n; i++) if (nodes[i].key == key) return nodes + i;
        return nullptr;
    }
    float value(float key, float other) const { const device Node* x = find(key); return x ? x->v : other; }
};
template <typename T> static const device T* index_of(const device T* v, int n, T x) {
    for (int i = 0; i < n; i++) if (v[i] == x) return v + i;
    return nullptr;
}
"""
FIRST = """
static const device Node* first(const device Node* nodes, int n) { return n > 0 ? nodes + n - 1 : nullptr; }
"""

CASES = {
    "search": (
        FIND,
        """
        const device Node* a = find(nodes, count, 5);
        out[0] = a ? a->v : -1;
        const device Node* b = find(nodes, count, 6);
        out[1] = b ? b->v : -1;
        if (const device Node* c = find(nodes, 1, 1)) out[2] = c->v;
        out[3] = find(nodes, count, 3)->v;
        """,
        [6, -1, 2, 4],
    ),
    "two buffers": (
        FIND_IN_TWO,
        """
        const device Node* a = find(nodes, more, count, 5);
        out[0] = a ? a->v : -1;
        a = find(nodes, more, count, 13);
        out[1] = a ? a->v : -1;
        a = find(nodes, more, count, 4);
        out[2] = a ? a->v : -1;
        """,
        [6, 14, -1],
    ),
    "moved parameter": (
        WALK,
        """
        const device Node* a = find(nodes, nodes + count, 5);
        out[0] = a ? a->v : -1;
        a = find(nodes, nodes + count, 6);
        out[1] = a != nullptr ? a->v : -1;
        a = find(nodes, nodes + count, 7);
        if (!a) out[2] = 5; else out[2] = a->key;
        """,
        [6, -1, 7],
    ),
    "logical operators": (
        FIND,
        """
        if (count > 1 && find(nodes, count, 5)) out[0] = 2; else out[0] = 3;
        bool found = count > 100 || find(nodes, count, 4) != nullptr;
        out[1] = found;
        if (count > 100) out[2] = 1; else if (auto n = find(nodes, count, 5)) out[2] = n->v; else out[2] = 3;
        int hits = 0;
        for (int i = 0; i < 10; i++) hits += find(nodes, count, i) ? 1 : 0;
        out[3] = hits;
        """,
        [2, 0, 6, 4],
    ),
    "loop conditions": (
        FIND,
        """
        float key = 1;
        int steps = 0;
        while (const device Node* a = find(nodes, count, key)) { key = a->key + 2; steps++; }
        out[0] = steps;
        key = 1;
        steps = 0;
        while (find(nodes, count, key)) { key += 2; if (steps > 100) break; if (key == 3) continue; steps++; }
        out[1] = steps;
        steps = 0;
        do { if (steps == 1) { steps = 5; continue; } steps++; } while (find(nodes, count, steps));
        out[2] = steps;
        """,
        [4, 3, 6],
    ),
    "linked list": (
        LISTS,
        """
        float s = 0;
        for (const device Node* p = nodes; p; p = following(nodes, next, int(p - nodes))) s += p->v;
        out[0] = s;
        out[1] = last(nodes, next, 0)->v;
        const device Node* n = last(nodes, next, -1);
        out[2] = n ? 1 : 0;
        const device Node* q = following(nodes, next, 2);
        out[3] = q ? q->v : -1;
        """,
        [12, 6, 0, -1],
    ),
    "calls of calls": (
        FIND + EITHER,
        """
        out[0] = value(either(nodes, count, 9, 5), 0);
        out[1] = value(either(nodes, count, 3, 5), 0);
        out[2] = value(either(nodes, count, 9, 8), 11);
        out[3] = value(nullptr, 7);
        """,
        [6, 4, 11, 7],
    ),
    "written elements": (
        SLOT,
        """
        device Node* a = slot(put, 4, 5);
        if (a) a->v = 8;
        device Node* b = slot(put, 4, 6);
        if (b) { b->v = 9; b->key += 1; }
        device Node* c = slot(put, 2, 6);
        out[0] = put[0].key * 10 + put[0].v;
        out[1] = put[1].key * 10 + put[1].v;
        out[2] = c ? 1 : 0;
        """,
        [58, 79, 0],
    ),
    "other memories": (
        LARGEST,
        """
        float v[4] = {nodes[0].v, nodes[2].v, nodes[1].v, 1};
        thread float* p = largest(v, 4, 0);
        if (p) *p = 10;
        out[0] = v[1];
        p = largest(v, 4, 100);
        out[1] = p ? 1 : 0;
        threadgroup float g[4];
        for (int i = 0; i < 4; i++) g[i] = nodes[i].v;
        threadgroup float* q = same(g, 4, 6);
        if (q) *q = 10;
        out[2] = g[2];
        q = same(g, 4, 100);
        out[3] = q ? 1 : 0;
        """,
        [10, 0, 10, 0],
    ),
    "members and templates": (
        TABLE,
        """
        Table t{nodes, count};
        const device Node* a = t.find(5);
        out[0] = a ? a->v : -1;
        out[1] = t.value(4, -2);
        const device int* p = index_of(next, count, 2);
        out[2] = p ? p[1] : -7;
        out[3] = index_of(next, count, 9) ? 1 : 2;
        """,
        [6, -2, -1, 2],
    ),
    "always null": (
        FIRST,
        """
        const device Node* a = first(nodes, 2);
        out[0] = a ? a->v : -1;
        const device Node* b = first(nodes, 0);
        out[1] = b ? b->v : -1;
        """,
        [4, -1],
    ),
    "pointer that starts again": (
        "",
        """
        float s = 0;
        const device Node* p = nullptr;
        for (int i = 0; i < 6; i++) {
            p = p ? p + 1 : nodes;
            if (p == nodes + count) p = nullptr;
            s = s * 10 + (p ? p->key : 0);
        }
        out[0] = s;
        s = 0;
        int n = 0;
        for (const device Node* q = nodes + 1; q; q = q && q->key > 6 ? nullptr : q + 1, n++) {
            if (q->key == 5) continue;
            s = s * 10 + q->v + n;
        }
        out[1] = s;
        """,
        [135701, 50],
    ),
}

PICK = """
static float key_at(const device Node* p, int i) { return p[i].key; }
"""
CASES["conditions with side effects"] = (
    PICK,
    """
    int n = 0;
    float s = 0;
    const device Node* p = nodes;
    for (int i = 0; i < 4; i++) { p = n++ < 2 ? nodes + 1 : more + 2; s = s * 10 + p->key; }
    out[0] = s + n * 10000;
    s = 0;
    for (int i = 0; i < 2; i++) { const device Node* q = n++ < 5 ? nodes + 1 : more; s = s * 10 + q->key; }
    for (int i = 0; i < 2; i++) s = s * 10 + key_at(n++ < 7 ? nodes + 1 : more, 1);
    out[1] = s + n * 10000;
    n = 0;
    s = 0;
    for (const device Node* q = nodes; q; q = ++n < 3 ? nodes + n : nullptr) s = s * 10 + q->v;
    out[2] = s + n * 10000;
    """,
    [43465, 84163, 30246],
)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_pointers_or_null_have_the_values_of_metal(tmp_path, target, case):
    functions, body, expected = CASES[case]
    source = f"{HEADER}{functions}{KERNEL}{body}}}\n"
    buffers = [("f", [0.0] * 4), *NODES, *FOLLOWING, *MORE, ("f", [0.0] * 8)]
    values = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert values[: len(expected)] == expected


CUDA = """
struct Node { float key; float v; };
__device__ const Node* find(const Node* nodes, int n, float key) {
    for (int i = 0; i < n; i++) if (nodes[i].key == key) return &nodes[i];
    return nullptr;
}
__device__ const Node* following(const Node* nodes, const int* next, const Node* p) {
    int i = next[p - nodes];
    if (i < 0) return NULL;
    return nodes + i;
}
__global__ void run(float* out, const Node* nodes, const int* next) {
    int count = next[0] + 3;
    const Node* a = find(nodes, count, 5);
    out[0] = a ? a->v : -1;
    a = find(nodes, count, 6);
    out[1] = a ? a->v : -1;
    float s = 0;
    for (const Node* p = nodes; p != nullptr; p = following(nodes, next, p)) s += p->v;
    out[2] = s;
    out[3] = count > 100 || find(nodes, count, 7) ? 1 : 0;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_cuda_pointers_or_null_have_the_values_of_cuda(tmp_path, target):
    buffers = [("f", [0.0] * 4), *NODES, *FOLLOWING]
    values = kernel_values(tmp_path, CUDA, target, buffers, 1, suffix=".cu")[0]
    assert values == [6, -1, 12, 1]
