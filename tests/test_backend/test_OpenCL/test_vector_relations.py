"""OpenCL C vector comparisons are -1 in each true lane, and ``select``, ``?:``, ``any`` and ``all`` read top bits.

The importer converted CrossGL's boolean lanes to 1. The forms were run on GLSL, HLSL, WGSL, Slang and SPIR-V.
"""

from __future__ import annotations

import pytest

import crosstl

_KERNEL = """__kernel void run(__global int4* o, __global const float4* x, __global const uint4* w) {
  int4 a = o[0], b = o[1];
  float4 p = x[0], q = x[1];
  uint4 u = w[0];
  BODY
}
"""


def _import(tmp_path, body, target="cgl"):
    path = tmp_path / "kernel.cl"
    path.write_text(_KERNEL.replace("BODY", body))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("a < b", "(-vec4<i32>(a < b))"),
        ("p != q", "(-vec4<i32>(p != q))"),
        ("a > 0", "(-vec4<i32>(a > vec4<i32>(0)))"),
        ("!a", "(-vec4<i32>(a == vec4<i32>(0)))"),
        ("a && b", "(-vec4<i32>((a != vec4<i32>(0)) && (b != vec4<i32>(0))))"),
        ("(p < q) || (a == b)", "(-vec4<i32>((p < q) || (a == b)))"),
        ("isless(p, q)", "(-vec4<i32>(p < q))"),
        ("isnan(p)", "(-vec4<i32>(isnan(p)))"),
        ("isunordered(p, q)", "(-vec4<i32>(isnan(p) || isnan(q)))"),
        ("(a < b) & (p < q)", "((-vec4<i32>(a < b)) & (-vec4<i32>(p < q)))"),
        ("as_int4(p) & (p < q)", "(floatBitsToInt(p) & (-vec4<i32>(p < q)))"),
    ],
)
def test_a_vector_relation_is_minus_one(tmp_path, source, crossgl):
    assert f"o[2] = {crossgl};" in _import(tmp_path, f"o[2] = {source};")


def test_the_lanes_are_as_wide_as_the_operands(tmp_path):
    imported = _import(
        tmp_path,
        "double2 d = convert_double2(p.xy); long2 m = d < d.yx; o[2].x = m.x < 0;",
    )
    assert "vec2<i64> = (-vec2<i64>(d < d.yx))" in imported


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("select(a, b, a < b)", "mix(a, b, (a < b))"),
        ("select(a, b, u)", "mix(a, b, (vec4<i32>(u) < vec4<i32>(0)))"),
        ("a ? a : b", "mix(b, a, (a < vec4<i32>(0)))"),
        ("p < q ? a : b", "mix(b, a, (p < q))"),
        ("select(a, b, (a < b) & (p < q))", "mix(a, b, ((a < b) && (p < q)))"),
        ("select(a, b, ~(p < q))", "mix(a, b, (!(p < q)))"),
    ],
)
def test_a_selection_reads_the_top_bit_of_each_lane(tmp_path, source, crossgl):
    assert f"o[2] = {crossgl};" in _import(tmp_path, f"o[2] = {source};")


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("any(a < b)", "any((a < b))"),
        ("all(a)", "all((a < vec4<i32>(0)))"),
        ("any(a.x)", "i32(a.x < i32(0))"),
        ("select(a.x, b.x, a.y)", "((a.y != 0) ? b.x : a.x)"),
        ("a.x < b.x", "(a.x < b.x)"),
        ("isless(p.x, q.x)", "i32(p.x < q.x)"),
    ],
)
def test_scalars_keep_one_for_true(tmp_path, source, crossgl):
    assert f"o[2].x = {crossgl};" in _import(tmp_path, f"o[2].x = {source};")


@pytest.mark.parametrize(
    "target",
    ["opengl", "directx", "vulkan", "wgsl", "metal", "slang", "rust", "cuda", "hip"],
)
def test_every_target_takes_the_selection(tmp_path, target):
    body = "o[2] = select(a, b, p < q) + ~(a < b);"
    assert "select" in _import(tmp_path, body, target).lower().replace("mix", "select")


def test_a_logical_operator_on_a_call_of_unknown_type_is_left_as_written(tmp_path):
    assert "(unknown(a) && b)" in _import(tmp_path, "o[2] = unknown(a) && b;")
