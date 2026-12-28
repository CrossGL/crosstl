"""Checked glam matrix inverses preserve the Option tag and each column."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_backend.test_rust.test_rust_input_round_trip import translate


@pytest.mark.parametrize(
    "kind", ("Mat2", "Mat3", "Mat3A", "Mat4", "DMat2", "DMat3", "DMat4")
)
def test_glam_checked_inverse_returns_an_option(kind):
    source = f"""
use spirv_std::glam::*;
fn invert(m: {kind}) -> {kind} {{ m.try_inverse().unwrap_or_default() }}
"""
    code = translate(source, "cgl")
    mapped = kind.lower().rstrip("a")
    assert f"Option_{mapped} glam_{mapped}_try_inverse(" in code
    assert f"Option_{mapped}_unwrap_or(glam_{mapped}_try_inverse(m)" in code


def _kernel(n):
    axes = "xyzw"[:n]
    columns = []
    writes = []
    for c in range(n):
        values = ", ".join(f"fin[i + {n*c+r}]" for r in range(n))
        columns.append(f"Vec{n}::new({values})")
    for matrix in ("fallback", "zero"):
        for column in axes:
            for row in axes:
                writes.append(
                    f"outp[o + {len(writes)+1}] = {matrix}.{column}_axis.{row};"
                )
    return f"""
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {{
    let i = (id.x as usize) * {n*n};
    let o = (id.x as usize) * {2*n*n+1};
    let m = Mat{n}::from_cols({", ".join(columns)});
    let hit = m.try_inverse();
    let fallback = hit.unwrap_or_default();
    let zero = m.inverse_or_zero();
    outp[o] = if hit.is_some() {{ 1.0 }} else {{ 0.0 }};
    {" ".join(writes)}
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("n", (2, 3, 4))
def test_inverse_success_payload_and_failure_fallbacks(tmp_path, target, n):
    identity = [float(c == r) for c in range(n) for r in range(n)]
    zero = [0.0] * (n * n)
    # A = u v^T with v^T u = 0, so (I + A)^-1 = I - A.
    v = [1.0] * (n - 1) + [-(n - 1) / 2]
    rank_one = [col * (r + 1) for col in v for r in range(n)]
    good = [i + a for i, a in zip(identity, rank_one)]
    inverse = [i - a for i, a in zip(identity, rank_one)]
    # glam multiplies the adjugate by the reciprocal determinant. For Mat2
    # only the determinant overflows here, so the finite zero inverse is Some.
    large = identity.copy()
    large[0] = large[n + 1] = 2.0**100
    rows = [
        (good, inverse),
        (rank_one, None),
        (zero, None),
        (large, zero if n == 2 else None),
    ]
    rows.append(([float("inf")] + identity[1:], None))
    data = []
    expected = []
    for matrix, result in rows:
        data.extend(matrix)
        if result is None:
            expected.extend([0.0] + identity + zero)
        else:
            expected.extend([1.0] + result + result)
    buffers = [("f", data), ("f", [77.0] * (len(expected) + 1))]
    assert kernel_values(tmp_path, _kernel(n), target, buffers, len(rows), ".rs") == [
        data,
        expected + [77.0],
    ]
