"""The type HLSL output gives an operation on a floating and an integer operand.

``x / 4 + u`` with ``float x`` and ``uint u`` is a float sum. The generator took the type of ``x / 4`` for ``int`` when
``x`` was declared with another spelling of ``float``, so it passed the whole sum to the exact unsigned-to-float
helper, which truncated it.
"""

import pytest

import crosstl
from tools.coverage import validators


def translate(tmp_path, body, declarations):
    path = tmp_path / "program.cgl"
    path.write_text(
        f"""shader P {{ RWStructuredBuffer<float> o @binding(0); RWStructuredBuffer<uint> n @binding(1);
        compute {{ @numthreads(1, 1, 1) void main() {{ {declarations} {body} }} }} }}""",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize(
    "declarations, expression, wanted",
    [
        ("var x: f32 = o[1];", "x / 4 + u", "((x / 4) + __crossgl_uint_to_float1(u))"),
        ("var x: f32 = o[1];", "4 * x - u", "((4 * x) - __crossgl_uint_to_float1(u))"),
        ("float x = o[1];", "x / 4 + u", "((x / 4) + __crossgl_uint_to_float1(u))"),
        (
            "vec3 x = vec3(o[1]);",
            "(ivec3(1, 2, 3) * x.y + u).z",
            "((int3(1, 2, 3) * x.y) + __crossgl_uint_to_float1(u))",
        ),
    ],
)
def test_the_unsigned_operand_alone_is_converted(
    tmp_path, declarations, expression, wanted
):
    code = translate(
        tmp_path, f"o[0] = {expression};", f"uint u = n[0]; {declarations}"
    )
    assert wanted in code, code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log
