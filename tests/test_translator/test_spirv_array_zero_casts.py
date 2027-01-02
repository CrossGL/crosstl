"""A scalar zero cast to an HLSL array initializes every nested array."""

import pytest

import crosstl
from tests.kernel_value_helpers import run_code
from tools.coverage import validators


def _assembly(tmp_path, element):
    source = tmp_path / "zero.hlsl"
    source.write_text(f"""
RWStructuredBuffer<{element}> dst : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {{
    {element} grid[2][3] = ({element}[2][3])0;
    dst[0] = grid[0][0];
    dst[1] = grid[1][2];
    grid[0][0] = 7;
    grid[1][2] = 9;
    dst[2] = grid[0][0] + grid[1][2];
    grid = ({element}[2][3])0;
    dst[3] = grid[0][0];
    dst[4] = grid[1][2];
}}
""")
    code = crosstl.translate(str(source), backend="vulkan", format_output=False)
    if validators.available("spirv"):
        verdict = validators.validate("spirv", code)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("element", ["float", "uint"])
def test_array_zero_has_the_constituent_type_of_each_row(tmp_path, element):
    if not validators.available("spirv"):
        pytest.skip("needs spirv-as and spirv-val")
    _assembly(tmp_path, element)


@pytest.mark.parametrize("element, fmt", [("float", "f"), ("uint", "I")])
def test_array_zero_fills_the_first_and_last_rows_again(tmp_path, element, fmt):
    code = _assembly(tmp_path, element)
    (values,) = run_code(tmp_path, None, code, [(fmt, [99] * 6)], 1)
    assert values == [0, 0, 16, 0, 0, 99]
