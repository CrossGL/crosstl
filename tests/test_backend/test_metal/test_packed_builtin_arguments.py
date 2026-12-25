"""Packed vectors passed to library functions convert to their aligned vectors."""

import pytest

import crosstl


@pytest.mark.parametrize(
    ("packed", "expression", "expected"),
    [
        ("packed_float3", "length(rows[id].v)", "length(float3(rows[id].v))"),
        ("packed_float2", "length(rows[id].v)", "length(float2(rows[id].v))"),
        (
            "packed_float3",
            "dot(rows[id].v, rows[0].v)",
            "dot(float3(rows[id].v), float3(rows[0].v))",
        ),
        (
            "packed_float4",
            "dot(rows[id].v, float4(1.0f))",
            "dot(float4(rows[id].v), float4(1.0))",
        ),
        ("packed_float3", "normalize(rows[id].v).x", "normalize(float3(rows[id].v)).x"),
        (
            "packed_uint3",
            "min(rows[id].v, uint3(2)).x",
            "min(uint3(rows[id].v), uint3(2)).x",
        ),
        (
            "packed_int2",
            "max(rows[id].v, rows[0].v).x",
            "max(int2(rows[id].v), int2(rows[0].v)).x",
        ),
    ],
)
def test_packed_argument(packed, expression, expected, tmp_path):
    path = tmp_path / "packed.metal"
    path.write_text(f"""
    #include <metal_stdlib>
    using namespace metal;
    struct Row {{ float w; {packed} v; }};
    kernel void run(device Row* rows [[buffer(0)]],
                    device float* output [[buffer(1)]],
                    uint id [[thread_position_in_grid]]) {{
        output[id] = {expression};
    }}
    """)
    output = crosstl.translate(str(path), "metal", format_output=False)
    assert expected in output
