"""CUDA's vector types have no operators, so ``-`` and ``~`` on them become componentwise helpers."""

from __future__ import annotations

import pytest

import crosstl


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    ("declared", "operator", "helper"),
    [
        ("ivec4", "~", "cgl_int4_complement"),
        ("uvec3", "~", "cgl_uint3_complement"),
        ("uvec3", "-", "cgl_uint3_neg"),
        ("ivec2", "-", "cgl_int2_neg"),
    ],
)
def test_a_vector_unary_operator_is_a_helper(
    tmp_path, target, declared, operator, helper
):
    path = tmp_path / "unary.cgl"
    path.write_text(f"""shader Unary {{
  compute {{
    RWStructuredBuffer<{declared}> data @register(u0);
    layout(local_size_x = 1) in;
    void main() {{ data[1] = {operator}data[0]; }}
  }}
}}
""")
    text = crosstl.translate(str(path), backend=target, format_output=False)
    assert f"data[1] = {helper}(data[0]);" in text
    assert f"({operator}value.x), ({operator}value.y)" in text
