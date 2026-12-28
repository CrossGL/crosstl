"""glam saturates the result of each integer component independently."""

import operator

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_backend.test_rust.test_rust_input_round_trip import translate


@pytest.mark.parametrize("family", ("I", "U"))
@pytest.mark.parametrize("width", (2, 3, 4))
def test_saturating_methods_lower_at_each_integer_vector_width(family, width):
    vector = f"{family}Vec{width}"
    source = f"""
use spirv_std::glam::*;
fn calc(a: {vector}, b: {vector}) -> {vector} {{
    let s = a.saturating_add(b);
    let d = s.saturating_sub(a);
    d.saturating_mul(b)
}}
"""
    code = translate(source, "cgl")
    assert ".saturating_" not in code
    for op in ("add", "sub", "mul"):
        assert f"glam_{vector.lower()}_saturating_{op}(" in code


_KERNEL = """
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &[SCALAR],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [VECTOR4],
) {
    let i = id.x as usize;
    let a = VECTOR3::new(data[i], data[i+1], data[i+2]);
    let b = VECTOR3::new(data[i+3], data[i+4], data[i+5]);
    outp[3*i] = a.saturating_add(b).extend(11);
    outp[3*i+1] = a.saturating_sub(b).extend(12);
    outp[3*i+2] = a.saturating_mul(b).extend(13);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("scalar", ("i32", "u32"))
def test_saturates_per_lane_at_signed_and_unsigned_boundaries(tmp_path, target, scalar):
    if scalar == "i32":
        vector, fmt, lo, hi = "IVec", "i", -(2**31), 2**31 - 1
        data = [lo, hi, -46341, -1, 1, -46341, lo, hi, 46340, 0, 2, -46340]
        data.extend([lo, hi, lo, 1, -1, 2])
    else:
        vector, fmt, lo, hi = "UVec", "I", 0, 2**32 - 1
        data = [hi, 0, 65536, 1, 1, 65536, hi, 1, 65535, 0, 2, 65535]
    groups = len(data) - 5
    expected = []
    for i in range(groups):
        for tail, op in enumerate((operator.add, operator.sub, operator.mul), 11):
            for j in range(i, i + 3):
                expected.append(max(lo, min(hi, op(data[j], data[j + 3]))))
            expected.append(tail)
    source = _KERNEL.replace("SCALAR", scalar).replace("VECTOR", vector)
    guard = [77] * 4
    buffers = [(fmt, data), (fmt, [77] * len(expected) + guard)]
    assert kernel_values(tmp_path, source, target, buffers, groups, ".rs") == [
        data,
        expected + guard,
    ]
