"""Numeric masks retain their full OpenCL C lane width."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def _translate(tmp_path, body):
    source = f"""shader Relations {{
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer readonly float* src;
            buffer int* outp;
            void main() {{
                vec2 a = vec2(src[0], src[1]);
                vec2 b = vec2(src[2], src[3]);
                {body}
            }}
        }}
    }}"""
    return translate(tmp_path, source, "relations.cgl")


@pytest.mark.parametrize(
    "op",
    (
        "isequal",
        "isnotequal",
        "isgreater",
        "isgreaterequal",
        "isless",
        "islessequal",
        "islessgreater",
    ),
)
def test_opencl_comparison_mask_types(tmp_path, op):
    code = _translate(
        tmp_path,
        f"""
        ivec2 flags = {op}(a, b);
        outp[0] = {op}(a.x, b.y);
        outp[1] = any(flags);
        outp[2] = all(flags);
        outp[3] = any(flags.y);
        outp[4] = all(flags.x);
    """,
    )
    assert f"int2 flags = {op}(a, b)" in code
    assert "any(flags)" in code and "all(flags)" in code
    assert code.count(" < 0)") == 2


def test_double_vector_comparisons_keep_their_64_bit_masks(tmp_path):
    code = _translate(
        tmp_path,
        """
        dvec2 x = dvec2(a);
        dvec2 y = dvec2(b);
        dvec2 z = select(x, y, isless(x, y));
        outp[0] = int(z.x);
        outp[1] = isless(x.x, y.y);
    """,
    )
    assert "select(x, y, " in code and "isless(x, y)" in code


def test_boolean_and_integer_masks_stay_distinct(tmp_path):
    code = _translate(
        tmp_path,
        """
        bvec2 flags = greaterThan(a, b);
        vec2 lhs = select(a, b, flags);
        vec2 rhs = select(a, b, uvec2(1u, 2u));
        outp[0] = int(bitselect(lhs, rhs, a).x);
        outp[1] = int(select(a.x, b.x, flags.x));
        outp[2] = int(all(flags));
        outp[3] = int(select(a, b, flags.x).x);
        outp[4] = int(select(flags.x, flags.y, flags.x));
        outp[5] = int(select(flags, not(flags), flags).y);
        outp[6] = int(select(dvec2(a), dvec2(b), flags).x);
    """,
    )
    assert "cgl_rule_builtin_select" not in code
    assert "select(a, b, flags)" in code
    assert "convert_long2(flags)" in code
    assert "bitselect(lhs, rhs, a)" in code
    assert "all(flags) != 0" in code


@pytest.mark.parametrize(
    "expression",
    (
        "isequal(a, 1.0)",
        "isgreater(1, 2)",
        "isless(a)",
        "isnotequal(src, src)",
        "any(1u)",
        "all(a)",
        "not(1)",
        "bitselect(a, b, ivec2(1))",
        "select(a, b, 1)",
        "select(a, b, a)",
        "select(a, dvec2(b), ivec2(0))",
        "select(a, b, i16vec2(0))",
    ),
)
def test_unmatched_opencl_relations_are_refused(tmp_path, expression):
    with pytest.raises(OpenCLLoweringRefused):
        _translate(tmp_path, f"outp[0] = {expression};")
