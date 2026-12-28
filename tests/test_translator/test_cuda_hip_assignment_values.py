"""Assignments used as values in CUDA and HIP output.

``max(3, (x = y))`` called ``fmaxf`` for integers, because the type of an assignment was not known, and
``(x = 4) + w`` was refused. ``(v.yx = e).x`` wrote several statements where C++ takes one expression. The output is
plain C++ here, so the translated kernel runs on the host.
"""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
RWStructuredBuffer<float> o : register(u0);
struct Record { int3 lanes; };
void increment(inout int2 value) { value += 1; }
int2 pick(inout int index) { index = 1; return int2(5, 6); }
[numthreads(1, 1, 1)]
void compute_main() {
    int x = 1, w = 7, i = 0;
    int2 v = int2(8, 9);
    int4 q = int4(1, 2, 3, 4);
    int2 b[3];
    b[0] = 1; b[1] = 2; b[2] = 3;
    Record r;
    float2 g;
    %s
}
"""
# CUDA and HIP declare these for each integer type.
HEADERS = """
template <class T> T max(T a, T b) { return a < b ? b : a; }
template <class T> T min(T a, T b) { return b < a ? b : a; }
template <class T> T abs(T a) { return a < 0 ? -a : a; }
"""
CASES = {
    # 16777217 is the first integer that a float cannot hold.
    "max": ("o[0] = max(3, (x = 16777217)) - 16777216;", [1]),
    "min": ("o[0] = min((x = 16777217), 20000000) - 16777216;", [1]),
    "abs": ("o[0] = abs(x = -16777217) - 16777216;", [1]),
    "sum": ("o[0] = (x = 4) + w; o[1] = x;", [11, 4]),
    "compound": ("o[0] = (x += 4) * w; o[1] = x;", [35, 5]),
    "negation": ("o[0] = -(x = 4);", [-4]),
    "nested": ("o[0] = (x = (w = 5) + 1) * 2;", [12]),
    "element": ("o[0] = (b[1].x = 4) + w; o[1] = b[1].x;", [11, 4]),
    "vector": ("o[0] = ((v = int2(1, 2)) + int2(3, 4)).y;", [6]),
    "dot": ("o[0] = dot((g = float2(1, 2)), float2(3, 4));", [11]),
    "swizzle": (
        "o[0] = (v.yx = int2(1, 2)).x + w; o[1] = v.x; o[2] = v.y;",
        [8, 2, 1],
    ),
    "swizzle_chain": (
        "q.xy = (q.zw = v); o[0] = q.x; o[1] = q.y; o[2] = q.z; o[3] = q.w;",
        [8, 9, 8, 9],
    ),
    "member_swizzle": (
        "v = (r.lanes.zx = v); o[0] = r.lanes.z; o[1] = r.lanes.x; o[2] = v.y;",
        [8, 9, 9],
    ),
    "swizzle_index_once": (
        "b[2] = (b[i++].yx = int2(5, 6));"
        "o[0] = i; o[1] = b[0].x; o[2] = b[0].y; o[3] = b[1].x; o[4] = b[2].x;",
        [1, 6, 5, 2, 5],
    ),
    "loop_update": (
        "for (int m = 0; m < 3; v.yx += 1) { m++; } o[0] = v.x; o[1] = v.y;",
        [11, 12],
    ),
    "loop_update_list": (
        "for (int j = 0; j < 3; q.wx = q.xw, j++) { o[j] = q.x; }",
        [1, 4, 1],
    ),
    # DXC evaluates the call, which changes the index, before the target.
    "swizzle_value_first": (
        "v = (b[i].yx = pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;",
        [1, 5, 5],
    ),
    "swizzle_compound_value_first": (
        "v = (b[i].yx *= pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = b[1].x;",
        [1, 10, 12],
    ),
    # Source variables that have the names of the temporaries.
    "index_name_in_target": (
        "int cgl_index_0 = 1; v = (b[cgl_index_0].yx = int2(5, 6));"
        "o[0] = b[0].y; o[1] = b[1].y; o[2] = v.y;",
        [1, 5, 6],
    ),
    "index_name_in_value": (
        "int cgl_index_0 = 4, cgl_assigned_0 = 3;"
        "v = (b[i].yx = int2(cgl_index_0, cgl_assigned_0)); o[0] = b[0].y; o[1] = v.y;",
        [4, 3],
    ),
    # The call copies the swizzle in and out through the same helper.
    "inout_index_once": (
        "increment(b[i++].yx); o[0] = i; o[1] = b[0].x; o[2] = b[1].x;",
        [1, 2, 2],
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", CASES)
def test_value_of_an_assignment(tmp_path, name, backend):
    statements, expected = CASES[name]
    path = tmp_path / "program.hlsl"
    path.write_text(PROGRAM % statements, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"o": [0.0] * len(expected)})
    assert result["o"] == expected


# Programs in languages that load the index ``i`` before the call that changes it.
TARGET_FIRST = {
    "slang": (
        PROGRAM % "v = (b[i].yx = pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;"
    ),
    "comp": (
        """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
ivec2 pick(inout int j) { j = 1; return ivec2(5, 6); }
void main() {
    int i = 0;
    ivec2 b[2]; b[0] = ivec2(1); b[1] = ivec2(2);
    ivec2 v = (b[i].yx = pick(i));
    o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;
}
"""
    ),
    # An assignment has no value in WGSL, but the update of a loop is written as an expression.
    "wgsl": (
        """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
fn pick(j: ptr<function, i32>) -> vec2<i32> { *j = 1; return vec2<i32>(5, 6); }
@compute @workgroup_size(1)
fn main() {
    var i: i32 = 0;
    var b: array<vec2<i32>, 2>;
    b[0] = vec2<i32>(1); b[1] = vec2<i32>(2);
    for (; i < 1; b[i].yx = pick(&i)) {}
    o[0] = f32(b[0].y); o[1] = f32(b[1].y); o[2] = f32(b[0].y);
}
"""
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("extension", TARGET_FIRST)
def test_index_is_fixed_before_the_value(tmp_path, extension, backend):
    path = tmp_path / f"program.{extension}"
    path.write_text(TARGET_FIRST[extension].lstrip(), encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    buffer = "data.o" if extension == "comp" else "o"
    result = run_on_host(tmp_path, HEADERS + code, {buffer: [0.0] * 3})
    assert result[buffer] == [5, 2, 5]
