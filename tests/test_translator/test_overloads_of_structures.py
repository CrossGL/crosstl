"""Overloads that call other overloads of their name are no recursion, and no loop in OpenGL output."""

import pytest

import crosstl
from crosstl.translator.codegen.call_graph import RecursionUnsupportedError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """RWStructuredBuffer<int> a;
RWStructuredBuffer<float> o;
static int n = 0;
struct A { float2 y; int x[2]; };
struct C { A a; float z; };
void put(float v) { o[n] = v; n += 1; }
void put(int v) { put(v + 0.5); }
void put(float2 v) { put(v.x); put(v.y); }
void put(A v) { put(v.y); put(v.x[0]); put(v.x[1]); }
void put(C v) { put(v.a); put(v.z); }
[shader("compute")][numthreads(1, 1, 1)]
void main() {
    C v;
    v.a.y = float2(a[0], 2);
    v.a.x[0] = 3;
    v.a.x[1] = 4;
    v.z = 5;
    put(v);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_overload_calls_the_overloads_of_the_members(tmp_path, target):
    buffers = [("i", [1]), ("f", [0.0] * 5)]
    values = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=".slang")
    assert values[1] == [1, 2, 3.5, 4.5, 5]


def test_an_overload_that_calls_itself_is_still_refused(tmp_path):
    source = tmp_path / "kernel.slang"
    source.write_text(SOURCE.replace("put(v.a); put(v.z);", "put(v); put(v.z);"))
    with pytest.raises(RecursionUnsupportedError):
        crosstl.translate(str(source), "wgsl")


LAST_CALLS = """RWStructuredBuffer<int> a : register(u1);
RWStructuredBuffer<float> o : register(u2);
void put(float v, int n) { o[n] = v; }
void put(int v, int n) { put(v * 0.5, n); }
void put(uint v, int n) { if (v > 3) { put(int(v), n); } else { put(1.0, n); } }
[numthreads(1, 1, 1)]
void main() { put(a[0], 0); put(uint(a[1]), 1); put(2u, 2); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_overload_ends_with_a_call_of_another(tmp_path, target):
    buffers = [("i", [5, 7]), ("f", [0.0] * 3)]
    values = kernel_values(tmp_path, LAST_CALLS, target, buffers, 1, suffix=".hlsl")
    assert values[1] == [2.5, 3.5, 1]
