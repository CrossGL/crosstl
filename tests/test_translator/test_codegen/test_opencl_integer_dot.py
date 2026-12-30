"""The byte operations need either packed words or four signed or unsigned bytes."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from tests.test_backend.test_OpenCL.test_data_functions import PROGRAM

from .opencl_check import translate


def test_native_round_trip_keeps_the_data_instructions(tmp_path):
    code = translate(tmp_path, PROGRAM, "data.cl")
    assert "upsample(c, b)" in code
    assert "shuffle2(p," in code
    assert "return dot(x, y);" in code
    assert "return dot_acc_sat(x, y, acc);" in code
    assert "return dot_4x8packed_su_int(x, y);" in code
    assert "return dot_acc_sat_4x8packed_ss_int(x, y, acc);" in code
    assert "cl_dot_vec2i16(" in code


def test_packed_words_and_accumulators_allow_unsuffixed_literals(tmp_path):
    code = translate(
        tmp_path,
        """
        kernel void k(global uint* outp, uchar4 x, char4 y, uint i) {
            outp[0] = dot_acc_sat(x, x, 0);
            outp[1] = dot_acc_sat(y, y, 0u);
            outp[2] = dot_4x8packed_uu_uint(0, i);
            outp[3] = dot_acc_sat_4x8packed_ss_int(i, 8u, 0u);
            outp[4] = dot_4x8packed_su_int(i++, 0);
        }
    """,
        "implicit.cl",
    )
    assert "uint cgl_dot_acc_sat_uu(uchar4 x, uchar4 y, uint acc)" in code
    assert "int cgl_dot_acc_sat_ss(char4 x, char4 y, int acc)" in code
    assert code.count("++") == 1
    assert "cgl_dot_4x8packed_su_int((i_copy++), 0)" in code


def test_float_dot_keeps_the_geometric_overload(tmp_path):
    code = translate(
        tmp_path,
        """
        shader Regular {
            compute {
                buffer float* data;
                void main() {
                    vec4 a = vec4(data[0]);
                    data[1] = dot(a, a);
                }
            }
        }
    """,
        "float.cgl",
    )
    assert "dot(a, a)" in code
    assert "cgl_dot" not in code


@pytest.mark.parametrize(
    "call",
    [
        "dot_acc_sat(x, y)",
        "dot_acc_sat(x, y, 0.5)",
        "dot_acc_sat(x, y, ivec2(1))",
        "dot_acc_sat(i8vec2(1), i8vec2(2), 0)",
        "dot_acc_sat(ivec4(1), ivec4(2), 0)",
        "dot_4x8packed_ss_int(vec4(1.0), 2u)",
        "dot_acc_sat_4x8packed_su_int(1, 2)",
        "dot_acc_sat_4x8packed_uu_uint(1, 2, false)",
    ],
)
def test_malformed_byte_dot_is_refused(tmp_path, call):
    shader = """
        shader Bad {
            compute {
                buffer int* outp;
                void main() {
                    i8vec4 x; u8vec4 y;
                    outp[0] = CALL;
                }
            }
        }
    """.replace("CALL", call)
    with pytest.raises(OpenCLLoweringRefused, match=call.split("(")[0]):
        translate(tmp_path, shader, "bad.cgl")


@pytest.mark.parametrize(
    "vector, result, suffix", [("char4", "int", "ss"), ("uchar4", "uint", "uu")]
)
def test_byte_dot_keeps_the_full_word_for_equal_signedness(
    tmp_path, vector, result, suffix
):
    code = translate(
        tmp_path,
        f"""
        kernel void k(global {result}* outp, {vector} x, {vector} y) {{
            outp[0] = dot(x, y);
        }}
        """,
        "full.cl",
    )
    assert f"{result} cgl_dot_{suffix}({vector} x, {vector} y)" in code
    assert f"outp[0] = cgl_dot_{suffix}(x, y);" in code
