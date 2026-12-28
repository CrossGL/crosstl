"""HLSL implicitly broadcasts scalar values assigned to vector members."""

import crosstl
from tests.kernel_value_helpers import kernel_values

_SOURCE = """
RWStructuredBuffer<float4> values : register(u0);
float nextValue(inout uint counter) {
    counter += 1u;
    return float(counter) + 0.5;
}
[numthreads(1, 1, 1)] void main() {
    uint count = 0u;
    RayDesc ray;
    ray.Origin = 0;
    ray.Direction = nextValue(count);
    values[0] = float4(ray.Origin + ray.Direction, float(count));
    float4 result = nextValue(count);
    result.yz *= count;
    values[1] = result;
    values[2] = count;
}
"""


def test_scalar_assignments_convert_before_broadcasting(tmp_path):
    path = tmp_path / "ray.hlsl"
    path.write_text(_SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "ray.Origin = Vec3::splat(0.0);" in code
    assert "ray.Direction = Vec3::splat(nextValue(&mut count));" in code
    assert code.count("nextValue(&mut count)") == 2
    assert "Vec2::splat" not in code
    assert "values[1] = result;" in code


def test_broadcasting_a_scalar_evaluates_it_once(tmp_path):
    [values] = kernel_values(
        tmp_path, _SOURCE, "rust", [("f", [-1.0] * 12)], 1, ".hlsl"
    )
    assert values == [1.5, 1.5, 1.5, 1.0] + [2.5, 5.0, 5.0, 2.5] + [2.0] * 4
