"""WGSL compares two operands of one type, so output replicates a scalar compared with a vector.

HLSL, MSL and CrossGL compare a vector with a scalar component by component.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
RWStructuredBuffer<uint> r : register(u0);
RWStructuredBuffer<float> f : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint x = r[id.x];
    int m = (int)r[id.x + 1];
    float g = f[id.x];
    uint2 u = uint2(x, 2);
    float3 v = float3(g, 1, 2);
    int4 w = int4(m, 1, -2, 3);
    if (any(CONDITION)) r[id.x] = 7;
}
"""


@pytest.mark.parametrize(
    "condition, expected",
    [
        ("u > 1", "(u > vec2<u32>(1))"),
        ("3 >= u", "(vec2<u32>(3) >= u)"),
        ("u == x", "(u == vec2<u32>(x))"),
        ("v < g", "(v < vec3<f32>(g))"),
        ("v != 1", "(v != vec3<f32>(1))"),
        ("1.5 <= v", "(vec3<f32>(1.5) <= v)"),
        ("w == m", "(w == vec4<i32>(m))"),
        ("w > -1", "(w > vec4<i32>(-1))"),
        # The scalar takes part in the usual conversions first.
        ("w < x", "(vec4<u32>(w) < vec4<u32>(x))"),
        ("v > m", "(v > vec3<f32>(f32(m)))"),
        ("u == 2.0", "(vec2<f32>(u) == vec2<f32>(2.0))"),
        # Two operands of one shape need no constructor.
        ("w == w.yxzw", "(w == w.yxzw)"),
        ("x < 3", "(x < 3)"),
    ],
)
def test_the_scalar_is_replicated(tmp_path, condition, expected):
    path = tmp_path / "probe.hlsl"
    path.write_text(SOURCE.replace("CONDITION", condition), encoding="utf-8")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert expected in code
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code, encoding="utf-8")
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr + code
