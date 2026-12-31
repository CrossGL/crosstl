"""Rows, columns and elements of matrices that a function writes through its ``out`` and ``inout`` parameters."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

# The values are those of DXC and slangc.
ROWS = """
RWStructuredBuffer<uint> i : register(u0);
RWStructuredBuffer<float> o : register(u1);
groupshared float3x3 shared_matrix;
static float3x3 global_matrix;
struct Pair { float3x3 m; ORDER float2x3 r; };

void up(inout float3 v, float x) { v += x; }
void up(inout float2 v, float x) { v *= x; }
void both(inout float3 v, inout float e) { v += e; e = 1; }
void exchange(inout float3 a, inout float3 b) { float3 c = a; a = b; b = c; }
int count(inout float3 v, inout int n) { v += n; n++; return n; }
float3x3 turned(float3x3 value) { float3x3 m = value; up(m[1], 3); return m; }

STAGE
[numthreads(1, 1, 1)]
void main() {
    uint one = i[0];
    int k = 2;
    float3x3 m = float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9);
    float2x3 q = (float2x3)m;
    Pair s;
    s.m = m;
    s.r = q;
    shared_matrix = m;
    global_matrix = m;
    up(shared_matrix[one], 2);
    up(global_matrix[2], 3);
    up(s.r[1], 4);
    for (int j = 0; j < 3; j++) up(m[j], j);
    if (count(m[0], k) > 2) up(m[2], 1);
    float r = count(m[k - 3], k) + count(m[k - 4], k);
    both(q[0], q[1][2]);
    exchange(m[one], m[2]);
    o[0] = shared_matrix[1].y;
    o[1] = global_matrix[2].z;
    o[2] = s.r[1].x;
    o[3] = turned(s.m)[1].z;
    o[4] = r;
    o[5] = q[0].x * 10 + q[1].z;
    o[6] = m[1].x * 100 + m[2].x;
    o[7] = k;
}
"""

# Another invocation may write the other rows, so a call must not write them back.
STORED = """
RWStructuredBuffer<float2x3> m : register(u0);
RWStructuredBuffer<float> o : register(u1);
void up(inout float3 v, float x) { v = v * 10 + x; }
void both(inout float3 v, inout float e) { v += e; e = 1; }
[numthreads(1, 1, 1)]
void main() {
    uint i = 0;
    up(m[0][1], 2);
    up(m[i][i], 3);
    both(m[1][0], m[1][1][2]);
    m[1][1] = modf(m[1][1] / 4, m[0][0]);
    o[0] = 1;
}
"""

RESULTS = """
RWStructuredBuffer<uint> i : register(u0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    uint one = i[0];
    float3x3 m = float3x3(1.5, 2.25, 3, 4, 5, 6, 7, 8, 9);
    o[0] = modf(m[0], m[one]).x;
    o[1] = m[1].y;
    sincos(m[0], m[2], m[1]);
    o[2] = round(m[1].x * 100);
    o[3] = round(m[2].y * 100);
    m[0] = frexp(m[0], m[1]);
    o[4] = m[0].z;
    o[5] = m[1].z;
    sincos(m._m00, m._m01, m._m02);
    o[6] = round(m._m01 * 100);
}
"""

COLUMNS = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Input { uint i[]; };
layout(std430, binding = 1) buffer Output { float o[]; };
void main() {
    float one = float(i[0]);
    mat3x4 m = mat3x4(one);
    vec4 v = vec4(one, 2.0, 3.0, 4.5);
    vec4 a = modf(v.xy * mat4x2(one, 1, 2, 3, 4, 5.5, 6, 7) - vec4(1.25), m[2]);
    vec4 b = modf(transpose(mat4x3(m))[1] * v.w, m[i[0]]);
    ivec4 e;
    m[0] = frexp(m[1], e);
    o[0] = a.x;
    o[1] = m[2].z;
    o[2] = b.y + b.z;
    o[3] = m[1].y;
    o[4] = m[0].y;
}
"""


def _values(tmp_path, source, target, buffers, suffix=".hlsl"):
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix, dx_layout=target == "directx"
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", [".hlsl", ".slang"])
def test_functions_change_rows(tmp_path, suffix, target):
    slang = suffix == ".slang"
    source = ROWS.replace("STAGE", '[shader("compute")]' if slang else "")
    source = source.replace("ORDER ", "" if slang else "row_major ")
    buffers = [("I", [1]), ("f", [0.0] * 8)]
    values = _values(tmp_path, source, target, buffers, suffix)[1]
    assert values == [7.0, 12.0, 8.0, 9.0, 9.0, 71.0, 1005.0, 5.0]


@pytest.mark.parametrize("target", TARGETS)
def test_functions_change_rows_in_a_buffer(tmp_path, target):
    buffers = [("f", [float(i + 1) for i in range(12)]), ("f", [0.0])]
    values = _values(tmp_path, STORED, target, buffers)[0]
    assert values == [2.0, 22, 2, 42, 0, 62, 19, 0, 21, 0.5, 23, 0.25]


def test_a_changed_row_leaves_the_others_alone(tmp_path):
    source = tmp_path / "stored.hlsl"
    source.write_text(STORED)
    code = crosstl.translate(str(source), backend="opengl", format_output=False)
    body = re.search(r"void up_rows\(float x\) \{(.*?)\n\}", code, re.DOTALL)
    stores = re.findall(r"^ *(\S+) = v\.[xyz];", body.group(1), re.MULTILINE)
    assert len(stores) == 3, code
    assert "inout mat" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_built_in_functions_write_rows(tmp_path, target):
    buffers = [("I", [1]), ("f", [0.0] * 7)]
    values = _values(tmp_path, RESULTS, target, buffers)[1]
    # The fractions and whole parts of (1.5, 2.25, 3), cos(1.5), sin(2.25), frexp(3) and sin(0.75).
    assert values == [0.5, 2.0, 7.0, 78.0, 0.75, 2.0, 68.0]


@pytest.mark.parametrize("target", TARGETS)
def test_built_in_functions_write_columns(tmp_path, target):
    buffers = [("I", [1]), ("f", [0.0] * 5)]
    values = _values(tmp_path, COLUMNS, target, buffers, ".comp")[1]
    assert values == [0.75, 13.0, 0.5, 4.0, 0.5]
