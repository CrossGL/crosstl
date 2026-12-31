"""Rust output shifts a value in its own type, and clamps integers of every width."""

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
shader Shifts {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<int> o @binding(0);
        RWStructuredBuffer<uint> u @binding(1);
        void main() {
            BODY
        }
    }
}
"""


def translate(tmp_path, body):
    path = tmp_path / "shifts.cgl"
    path.write_text(SOURCE.replace("BODY", body), encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_an_unsigned_count_keeps_a_signed_scalar(tmp_path):
    result = translate(tmp_path, "o[0] = (o[1] >> u[0]) + 3; u[1] = u[2] << o[2];")
    assert "o[0] = ((o[1] >> u[0]) + 3);" in result
    assert "u[1] = (u[2] << o[2]);" in result


def test_an_unsigned_count_keeps_a_signed_vector(tmp_path):
    result = translate(
        tmp_path,
        "ivec2 v = ivec2(o[0], o[1]); uvec2 c = uvec2(u[0], u[1]); ivec2 a = v >> c; ivec2 b = v >> u[2]; "
        "o[2] = a.x + b.y;",
    )
    assert "let a: IVec2 = (v >> c.as_ivec2());" in result
    assert "let b: IVec2 = (v >> (u[2] as i32));" in result


def test_a_narrow_value_is_shifted_as_an_int(tmp_path):
    result = translate(tmp_path, "int16_t s = int16_t(o[0]); o[1] = s >> u[0];")
    assert "o[1] = ((s as i32) >> u[0]);" in result


def test_a_literal_shift_is_an_operand_of_its_own_type(tmp_path):
    result = translate(tmp_path, "o[0] = min(o[1], (1 << 7u) - 1);")
    assert "signed_min(o[1], ((1 << 7) - 1))" in result


def test_integer_scalars_are_clamped(tmp_path):
    result = translate(
        tmp_path,
        "o[0] = clamp(o[1], 1, 5); u[0] = clamp(u[1], 2u, u[2]); "
        "int64_t w = clamp(int64_t(o[1]), int64_t(1), int64_t(5)); o[2] = int(w);",
    )
    assert "o[0] = i32::min(i32::max(o[1], 1), 5);" in result
    assert "u[0] = u32::min(u32::max(u[1], 2), u[2]);" in result
    assert "i64::min(i64::max((o[1] as i64), (1 as i64)), (5 as i64))" in result


def test_the_larger_of_two_literals_has_a_type(tmp_path):
    body = "u[0] = uint(float(max(39u, 19u) & 63u)); u[1] = uint(float(min(-3, -4)) * -1.0); u[2] = max(3u, u[2]);"
    source = SOURCE.replace("BODY", body)
    buffers = [("i", [0]), ("I", [0, 0, 7])]
    values = kernel_values(tmp_path, source, "rust", buffers, 1, suffix=".cgl")
    assert [*values[1]] == [39, 4, 7]
