"""Pointers that choose between the threadgroup arrays of a kernel: the arrays become one.

The expected values are those of the same code compiled as C++.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

# Rust output keeps the arrays apart, and refuses pointers to some of them.
TARGETS = [target for target in VALUE_TARGETS if target != "rust"]

SWAPPED = """
kernel void k(device float* out [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup TYPE a[4]; threadgroup TYPE b[4];
  for (int j = 0; j < 4; ++j) a[j] = j + 1;
  threadgroup TYPE* now = a; threadgroup TYPE* next = b;
  for (uint s = 0; s < i + 1; ++s) {
    for (int j = 0; j < 4; ++j) next[j] = now[j] + now[(j + 1) & 3];
    threadgroup TYPE* t = now; now = next; next = t;
  }
  out[i] = now[0]FIRST + 100 * now[3]SECOND;
}
"""


def _swapped(name, first="", second=""):
    source = SWAPPED.replace("TYPE", name).replace("FIRST", first)
    return source.replace("SECOND", second), [503.0, 808.0, 1620.0, 3644.0]


PROGRAMS = {
    "swapped scalars": _swapped("float"),
    "swapped vectors": _swapped("float2", ".x", ".y"),
    "swapped vectors of three": _swapped("float3", ".x", ".z"),
    "structures, helpers and an array of pointers": (
        """
constant int N = 4;
struct P { float2 v; int n; };
static void fill(threadgroup P* p, int n) {
  for (int j = 0; j < n; ++j) { p[j].v = float2(j, j + 1); p[j].n = j; }
}
static float pick(threadgroup const P* p, threadgroup const P* q) { return p->v.y * 100 + q[1].n; }
kernel void k(device float* out [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup P a[N], b[N + 1], c[2]; threadgroup float g[3];
  fill(a, N); fill(&b[1], N); fill(c, 2);
  b->n = 7; (*c).n = 3; g[0] = 1; g[1] = 2; g[2] = 4;
  threadgroup P* rows[2] = {a, b};
  threadgroup P* q = i > 2 ? c : rows[i & 1] + 1;
  if (q == c) q->n += 50;
  out[i] = pick(q, i & 1 ? b : a) + q->n * 1000 + g[i % 3] + a[i].v.x;
}
""",
        [1202.0, 103.0, 1207.0, 53104.0],
    ),
}


def _translated(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("program", PROGRAMS)
def test_each_pointer_reads_its_array(tmp_path, program, target):
    source, expected = PROGRAMS[program]
    values = kernel_values(tmp_path, source, target, [("f", [0.0] * 4)], 4)
    assert values[0] == expected


@pytest.mark.parametrize(
    ("target", "declared"),
    [
        ("directx", "groupshared float2 k_a_b[8];"),
        ("opengl", "shared vec2 k_a_b[8];"),
        ("wgsl", "var<workgroup> a_b: array<vec2<f32>, 8>;"),
        ("metal", "threadgroup float2 a[4];"),
    ],
)
def test_the_arrays_are_one_where_pointers_are_indices(tmp_path, target, declared):
    code = _translated(tmp_path, PROGRAMS["swapped vectors"][0], target)
    assert declared in code
    language = {"directx": "hlsl", "opengl": "glsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize(
    "kernel",
    [
        # Each pointer has one array.
        "threadgroup float* p = a; threadgroup float* q = b; p[1] = 1; q[2] = 2;",
        # A function takes one of them as an array.
        "threadgroup float* p = i > 1 ? a : b; p[1] = 1; out[1] = sum(b);",
    ],
)
def test_other_arrays_keep_their_declaration(tmp_path, kernel):
    source = f"""
float sum(threadgroup const float (&v)[4]) {{ return v[0] + v[3]; }}
kernel void k(device float* out [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {{
  threadgroup float a[4], b[4];
  a[0] = 1; b[0] = 2; b[3] = 3;
  {kernel}
  out[i] = a[1] + b[2];
}}
"""
    code = _translated(tmp_path, source, "directx")
    assert "a_b" not in code


@pytest.mark.parametrize("suffix", [".cu", ".cl"])
@pytest.mark.parametrize("target", TARGETS)
def test_cuda_and_opencl_kernels(tmp_path, suffix, target):
    body = """
  for (int j = 0; j < 4; ++j) { a[j] = j; b[j] = 10 * j; }
  SPACE float* p = N > 2 ? a : b;
  SPACE float* q = p == a ? b : a;
  p[1] += q[3];
  out[0] = a[1] + 100 * b[1];
}
"""
    if suffix == ".cu":
        head = "__global__ void k(float* out) {\n  __shared__ float a[4]; __shared__ float b[4]; int N = out[0];"
        body = body.replace("SPACE ", "")
    else:
        head = "__kernel void k(__global float* out) {\n  __local float a[4]; __local float b[4]; int N = out[0];"
        body = body.replace("SPACE", "__local")
    values = kernel_values(tmp_path, head + body, target, [("f", [3.0])], 1, suffix)
    assert values[0] == [1031.0]


def test_arrays_that_record_copies_reach_stay_apart(tmp_path):
    source = """
struct Bytes { uchar data[16]; };
struct Cursor { threadgroup uint* to; const device uint* from; };
void copy(Cursor c) { *((threadgroup Bytes*)c.to) = *((const device Bytes*)c.from); }
kernel void k(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  threadgroup uint a[8], b[4];
  threadgroup uint* either[2] = {a + 2, b};
  Cursor c = {either[i & 1], in};
  copy(c);
  out[i] = a[2] + b[0];
}
"""
    path = tmp_path / "records.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "groupshared uint a[8];" in code
    assert "groupshared uint b[4];" in code


# A variable that is no array is one of the choices.
WITH_ONE_VARIABLE = """
#include <metal_stdlib>
using namespace metal;

struct Pair { float a; float b; };

kernel void run(device float* o [[buffer(0)]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float3 left;
  threadgroup float3 right[8];
  left = float3(o[0], o[1], o[2]);
  right[0] = float3(4, 5, 6);
  threadgroup float3* selected = (o[3] > 0.0f) ? &left : right;
  selected[0] += float3(1.0f);

  threadgroup Pair one;
  threadgroup Pair many[2];
  one.a = 10.0f; one.b = 20.0f;
  many[1].a = 30.0f; many[1].b = 40.0f;
  threadgroup Pair* pair = &one;
  if (o[3] > 0.0f) { pair = many + 1; }
  pair->b += 5.0f;

  o[0] = left.x;
  o[1] = left.y + right[0].x;
  o[2] = selected->z;
  o[3] = pair->a + many[1].b;
  o[4] = one.b;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "chosen, expected",
    [(1.0, [2.0, 7.0, 4.0, 75.0, 20.0]), (0.0, [1.0, 7.0, 7.0, 50.0, 25.0])],
)
def test_a_pointer_chooses_a_variable_or_an_array(tmp_path, target, chosen, expected):
    buffers = [("f", (1.0, 2.0, 3.0, chosen, 0.0))]
    values = kernel_values(tmp_path, WITH_ONE_VARIABLE, target, buffers, 1)

    assert values[0] == expected
