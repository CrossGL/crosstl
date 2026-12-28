"""Check OpenCL C data function shapes and the unevaluated vec_step operand."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def _opencl(tmp_path, body):
    shader = (
        "shader Data { compute { buffer i64* outp; void main() { " + body + " } } }"
    )
    return translate(tmp_path, shader, "data.cgl")


@pytest.mark.parametrize(
    "hi,lo,result,cl_result",
    [
        ("i8", "u8", "i16", "short"),
        ("u8vec2", "u8vec2", "u16vec2", "ushort2"),
        ("i16vec3", "u16vec3", "ivec3", "int3"),
        ("u16", "u16", "uint", "uint"),
        ("int", "uint", "i64", "long"),
        ("uvec4", "uvec4", "u64vec4", "ulong4"),
    ],
)
def test_upsample_keeps_the_high_sign_and_doubles_element_width(
    tmp_path, hi, lo, result, cl_result
):
    body = f"{hi} x; {lo} y; {result} r = upsample(x, y);"
    assert f"{cl_result} r = upsample(x, y);" in _opencl(tmp_path, body)


def test_shuffle_takes_its_width_from_the_mask(tmp_path):
    code = _opencl(
        tmp_path,
        """
        vec2 x; uvec4 m; vec4 a = shuffle(x, m);
        i16vec4 y; i16vec4 z; u16vec2 n; i16vec2 b = shuffle2(y, z, n);
    """,
    )
    assert "float4 a = shuffle(x, m);" in code
    assert "short2 b = shuffle2(y, z, n);" in code


def test_vec_step_folds_types_and_unevaluated_expressions(tmp_path):
    code = _opencl(
        tmp_path,
        """
        int counter = 5;
        int a = vec_step(counter++);
        int b = vec_step(uvec2);
        int c = vec_step(vec3);
        int d = vec_step(vec4(0.0));
        outp[0] = counter;
    """,
    )
    assert "counter++" not in code
    assert "int a = 1; int b = 2; int c = 4; int d = 4;" in code


@pytest.mark.parametrize(
    "call",
    [
        "vec_step()",
        "vec_step(true)",
        "vec_step(outp)",
        "upsample(1, 2)",
        "upsample(1u, u16(2u))",
        "upsample(i64(1), u64(2))",
        "upsample(vec2(1.0), uvec2(0u))",
        "upsample(ivec2(1), 0u)",
        "shuffle(1, 0u)",
        "shuffle(vec3(1.0), uvec2(0u))",
        "shuffle(vec4(1.0), uvec3(0u))",
        "shuffle(vec4(1.0), ivec2(0))",
        "shuffle(i16vec2(1), uvec2(0u))",
        "shuffle2(vec2(1.0), vec4(2.0), uvec4(0u))",
        "shuffle2(vec2(1.0), ivec2(2), uvec2(0u))",
        "shuffle2(vec2(1.0), uvec2(0u))",
    ],
)
def test_invalid_data_operands_are_refused(tmp_path, call):
    with pytest.raises(OpenCLLoweringRefused, match=call.split("(")[0]):
        _opencl(tmp_path, f"outp[0] = {call};")
