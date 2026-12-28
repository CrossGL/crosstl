"""Componentwise scalar expressions in glam vector maps."""

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.kernel_value_helpers import kernel_values


def _shader(expression, scalar="float", vector="vec3"):
    return f"""
shader Map {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer {scalar}* fin;
        buffer {scalar}* outp;
        void main() {{
            {scalar} gain = fin[3];
            {vector} v = {vector}(fin[0], fin[1], fin[2]);
            {vector} r = {expression};
            outp[0] = r.x;
            outp[1] = r.y;
            outp[2] = r.z;
            outp[3] = gain;
        }}
    }}
}}
"""


def _rust(tmp_path, source):
    path = tmp_path / "map.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_chained_maps_scope_the_parameter_and_capture_the_outer_scalar(tmp_path):
    source = _shader(
        "v.map(lambda(float gain, gain + gain)).map(lambda(float x, x * gain))"
    )
    code = _rust(tmp_path, source)
    assert "v.map(|gain: f32| (gain + gain)).map(|x: f32| (x * gain))" in code
    assert "lambda(" not in code


@pytest.mark.parametrize(
    ("scalar", "vector", "kind", "expression", "expected"),
    [
        (
            "float",
            "vec3",
            "f",
            "v.map(lambda(float gain, gain + gain)).map(lambda(float x, x * gain))",
            (8, 16, 24, 4),
        ),
        ("double", "dvec3", "d", "v.map(lambda(double x, x + x))", (2, 4, 6, 4)),
        ("int", "ivec3", "i", "v.map(lambda(int x, -x + gain))", (3, 2, 1, 4)),
        ("uint", "uvec3", "I", "v.map(lambda(uint x, x * 3u))", (3, 6, 9, 4)),
    ],
)
def test_map_computes_each_component_once(
    tmp_path, scalar, vector, kind, expression, expected
):
    buffers = [(kind, [1, 2, 3, 4]), (kind, [99] * 4)]
    _, output = kernel_values(
        tmp_path, _shader(expression, scalar, vector), "rust", buffers, 1, ".cgl"
    )
    assert tuple(output) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "v.map(lambda(int x, x + x))",
        "v.map(lambda(float x, x > 0.0))",
        "v.map(lambda(float x, ++x))",
        "v.map(lambda(float x, gain = x))",
        "v.map(lambda(float x, x + missing))",
        "v.map(lambda(float x, x + v))",
        "gain.map(lambda(float x, x + x))",
        "v.map(gain)",
    ],
)
def test_reject_untyped_or_non_scalar_arithmetic(tmp_path, expression):
    with pytest.raises(RustLoweringRefused, match=r"\.map"):
        _rust(tmp_path, _shader(expression))
