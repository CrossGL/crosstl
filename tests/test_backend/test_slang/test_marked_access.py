"""Slang functions and generic calls whose meaning lies in types: aligned access, type tests, joined arguments."""

import crosstl
from crosstl.backend.slang.slang_generic_arguments import joined_type


def _cgl(tmp_path, body, functions=""):
    path = tmp_path / "program.slang"
    path.write_text(
        "RWStructuredBuffer<float4> o; uniform float4* data;\n"
        f"{functions}\n"
        '[shader("compute")] [numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {'
        f" int a = 7; float b = 2; uint c = 9; {body} }}",
        encoding="utf-8",
    )
    return " ".join(
        crosstl.translate(str(path), backend="cgl", format_output=False).split()
    )


def test_aligned_access_and_uniform_markers(tmp_path):
    code = _cgl(
        tmp_path,
        "storeAligned<16>(data + 1, loadAligned<16>(data)); o[asDynamicUniform(c)] = 1;"
        " dynamic_uniform uint i = c;",
    )
    assert "*(data + 1) = *data;" in code
    assert "o[c] = 1;" in code
    assert "uint i = c;" in code


def test_a_program_may_define_the_name(tmp_path):
    code = _cgl(
        tmp_path,
        "o[0] = asDynamicUniform(b);",
        "float asDynamicUniform(float x) { return x * 2; }",
    )
    assert "asDynamicUniform(b)" in code


def test_arguments_of_one_type_parameter_join(tmp_path):
    code = _cgl(
        tmp_path,
        "o[0] = float4(pick(a, b), pick(a, c), pick(b, b), pick(1, 2.0));",
        "T pick<T : IArithmetic>(T x, T y) { return x / y; }",
    )
    assert (
        "vec4(pick(float(a), b), pick(uint(a), c), pick(b, b), pick(float(1), 2.0))"
        in code
    )


def test_a_type_test_picks_the_branch_of_each_copy(tmp_path):
    code = _cgl(
        tmp_path,
        "o[0] = pick(a, b) + pick(a, a);",
        "T pick<T>(T x, T y) where T : IArithmetic where optional T : IInteger"
        " { if (T is IInteger) { return x - y; } return x / y; }",
    )
    assert "float pick_float(float x, float y) { { } return x / y; }" in code
    assert "return x - y;" in code


def test_the_type_numbers_join_to():
    assert joined_type(["int8_t", "int"]) == "int"
    assert joined_type(["half3", "float"]) == "float3"
    assert joined_type(["float", "float32_t"]) is None
    assert joined_type(["float2", "float3"]) is None
    assert joined_type(["Light", "float"]) is None
