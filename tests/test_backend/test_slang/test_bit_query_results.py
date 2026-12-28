"""Slang integer queries produce unsigned values before the surrounding operation."""

import pytest

from crosstl import translate
from tests.test_backend.test_slang.test_codegen import (
    generate_code,
    parse_code,
    tokenize_code,
)
from tools.coverage import lowering

QUERIES = (
    ("countbits", "bitCount"),
    ("firstbithigh", "findMSB"),
    ("firstbitlow", "findLSB"),
)
SOURCE = """
RWStructuredBuffer<int2> data;
RWStructuredBuffer<uint2> outputData;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    uint2 value = (~QUERY(data[i])) >> 1;
    outputData[i] = value;
}
"""


@pytest.mark.parametrize(("name", "crossgl"), QUERIES)
def test_unsigned_before_the_shift(tmp_path, name, crossgl):
    source = tmp_path / "scan.slang"
    source.write_text(SOURCE.replace("QUERY", name))
    cgl = translate(str(source), backend="cgl", format_output=False)
    assert f"~uvec2({crossgl}(data[i]))" in cgl
    glsl = translate(str(source), backend="glsl", format_output=False)
    assert f"~uvec2({crossgl}(data[i]))" in glsl


@pytest.mark.parametrize(("name", "crossgl"), QUERIES)
@pytest.mark.parametrize("target", ["slang", "glsl"])
def test_compiled_query_shifts_in_zeros(tmp_path, name, crossgl, target):
    if not lowering.can_lower(target):
        pytest.skip(f"Requires the {target} SPIR-V compiler and disassembler")
    source = tmp_path / "scan.slang"
    source.write_text(SOURCE.replace("QUERY", name))
    shader = translate(str(source), backend=target, format_output=False)
    assembly, log = lowering.lower(target, shader, debug=False)
    assert assembly, log
    assert "OpShiftRightLogical " in assembly
    assert "OpShiftRightArithmetic " not in assembly


def test_nested_queries_and_qualified_scalar_calls():
    source = """typedef int3 V;
    ByteAddressBuffer source;
    uint4 run(V x, uint i) {
        uint a = hlsl::firstbitlow(x.y);
        uint2 b = countbits(firstbithigh(x.xy));
        uint3 c = firstbitlow(x);
        uint2 d = countbits(source.Load2(i));
        uint4 e = countbits(uint4(i, i, i, i));
        return uint4(a, b, c.z) + e + d.x;
    }
    """
    code = generate_code(parse_code(tokenize_code(source)))
    assert "uint(findLSB(x.y))" in code
    assert "uvec2(bitCount(uvec2(findMSB(x.xy))))" in code
    assert "uvec3(findLSB(x))" in code
    assert "uvec2(bitCount(buffer_load2(source, i)))" in code
    assert "uvec4(bitCount(uvec4(i, i, i, i)))" in code


def test_user_function_retains_its_signed_result():
    source = """
    int countbits(float n) { return int(n) - 1; }
    int run(float x) { return countbits(x) >> 1; }
    """
    code = generate_code(parse_code(tokenize_code(source)))
    assert "countbits(x) >> 1" in code
    assert "bitCount(" not in code
