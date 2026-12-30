"""An HLSL read-modify-write uses the same vector on both sides of the update."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SHADER = """shader IndexedUpdate {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* result;
        int k;
        int next() { return k++; }
        void main() {
            k = 0;
            vec4 w[4];
            w[0] = vec4(result[0], 6.0, 7.0, 8.0);
            w[1] = vec4(8.0, 9.0, 10.0, 11.0);
            w[2] = vec4(11.0, 12.0, 13.0, 14.0);
            w[3] = vec4(4.0);
            BODY
            result[0] = q;
            result[1] = float(k);
            result[2] = w[0].x;
            result[3] = w[0].y;
            result[4] = w[1].x;
            result[5] = w[1].y;
        }
    }
}
"""


def _hlsl(tmp_path, body):
    path = tmp_path / "update.cgl"
    path.write_text(SHADER.replace("BODY", body), encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_capture_is_local_to_the_update_and_avoids_user_names(tmp_path):
    body = """int __crossgl_integer_index = 12;
        float __crossgl_swizzle_value = 6.0;
        float q = 0.0;
        if (result[0] > 0.0) {
            q = (w[k++].yx += vec2(__crossgl_swizzle_value)).x;
        }
        q += float(__crossgl_integer_index);"""
    text = _hlsl(tmp_path, body)
    # The user's own names stay as they are, and the index is read once, inside the branch.
    assert "int __crossgl_integer_index = 12;" in text
    assert "float __crossgl_swizzle_value = 6.0;" in text
    assert re.search(
        r"if [^{]*\{\s*int (index_\d+) = k\+\+;\s*"
        r"float2 (assigned_value_\d+) = float2\(\(w\[\1\]\.yx \+ .*?;\s*"
        r"w\[\1\]\.yx = \2;\s*q = \2\.x;\s*\}",
        text,
        re.DOTALL,
    ), text
    values = kernel_values(
        tmp_path,
        SHADER.replace("BODY", body),
        "directx",
        [("f", [1.0] + [0.0] * 5)],
        1,
        suffix=".cgl",
    )[0]
    assert values == [24.0, 1.0, 7.0, 12.0, 8.0, 9.0]


@pytest.mark.parametrize(
    "update",
    ["w[k].xy += vec2(2.0);", "w[k++].x += 2.0;", "w[k++].xy = vec2(2.0);"],
)
def test_single_accesses_do_not_need_captures(tmp_path, update):
    text = _hlsl(tmp_path, update + " float q = w[0].x;")
    assert "__crossgl_integer_index" not in text
    assert "__crossgl_swizzle_value" not in text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("float q = (w[k++].yx += vec2(2.0, 3.0)).x;", [8, 1, 8, 8, 8, 9]),
        ("float q = (w[next()].xy++).x;", [5, 1, 6, 7, 8, 9]),
        ("float q = (--w[k++].xy).y;", [5, 1, 4, 5, 8, 9]),
        ("w[k++].xy++; float q = w[0].y;", [7, 1, 6, 7, 8, 9]),
        (
            "uvec2 values[4]; values[0] = uvec2(3u); values[1] = uvec2(7u); "
            "int64_t count = 2; values[k++].yx <<= count; float q = float(values[0].x);",
            [12, 1, 5, 6, 8, 9],
        ),
        # The right operand reads k before the destination increments it.
        ("float q = (w[k++].yx += vec2(float(k + 1))).x;", [7, 1, 6, 7, 8, 9]),
        # The inner write updates w[0], then its value is added to w[1].
        (
            "float q = (w[k++].xy += (w[next()].xy += vec2(4.0))).x;",
            [17, 2, 9, 10, 17, 19],
        ),
        (
            "for (int j = 0; j < 2; w[k++].xy += vec2(1.0)) { j++; } float q = w[0].x;",
            [6, 2, 6, 7, 9, 10],
        ),
        (
            "float q = 1.0; if (result[0] < 0.0 && (w[k++].xy += vec2(2.0)).y > 0.0) { q = 9.0; }",
            [1, 0, 5, 6, 8, 9],
        ),
    ],
)
def test_dxc_updates_one_vector_and_returns_the_right_value(tmp_path, body, expected):
    (values,) = kernel_values(
        tmp_path,
        SHADER.replace("BODY", body),
        "directx",
        [("f", [5.0] + [-90.0] * 6)],
        1,
        suffix=".cgl",
    )
    assert values == [*expected, -90.0]
