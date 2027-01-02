"""Native wide and directed conversions retain precision, lanes and modifiers."""

from pathlib import Path

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def _convert(tmp_path, body):
    source = f"""shader Conversion {{
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* values;
            void main() {{ {body} }}
        }}
    }}"""
    return translate(tmp_path, source, "probe.cgl")


@pytest.mark.parametrize("mode", ["rte", "rtn", "rtp", "rtz"])
def test_wide_conversions_select_the_vector_overload(tmp_path, mode):
    code = _convert(
        tmp_path,
        f"""
        vec3 x = vec3(values[0], values[1], values[2]);
        i64vec3 signedValues = __cgl_convert_long_sat_{mode}(x);
        u64vec3 unsignedValues = __cgl_convert_ulong_{mode}(x);
        values[0] = float(signedValues.x) + float(unsignedValues.y);
    """,
    )
    assert f"convert_long3_sat_{mode}(x)" in code
    assert f"convert_ulong3_{mode}(x)" in code


@pytest.mark.parametrize("target,width", [("half", 16), ("float", 32), ("double", 64)])
def test_destination_precision_and_rounding(tmp_path, target, width):
    code = _convert(
        tmp_path,
        f"""
        int x = int(values[0]);
        values[1] = float(__cgl_convert_{target}_rtn(x));
    """,
    )
    assert f"convert_{target}_rtn(x)" in code
    assert ("cl_khr_fp16" in code) == (width == 16)
    assert ("cl_khr_fp64" in code) == (width == 64)


def test_metal_round_to_half_retains_both_conversions(tmp_path):
    source = Path(__file__).parents[2] / "conformance/cases/m_half_round/src.metal"
    code = translate(tmp_path, source.read_text(), source.name)
    assert code.count("#pragma OPENCL EXTENSION cl_khr_fp16 : enable") == 1
    assert "((float)(((half)(a[i]))))" in code


@pytest.mark.parametrize(
    "expression",
    [
        "half(values[0])",
        "(half)values[0]",
        "f16vec2(values[0]).y",
        "half()",
    ],
)
def test_temporary_half_conversions_enable_half_arithmetic(tmp_path, expression):
    code = _convert(tmp_path, f"values[1] = float({expression});")
    assert "((half)(" in code
    assert (
        "#ifdef cl_khr_fp16 #pragma OPENCL EXTENSION cl_khr_fp16 : enable #endif"
        in code
    )
    assert "cl_khr_fp64" not in code


@pytest.mark.parametrize("target", ["double", "int"])
def test_other_temporary_conversions_do_not_enable_half(tmp_path, target):
    code = _convert(tmp_path, f"values[1] = float(({target})values[0]);")
    assert f"(({target})(" in code
    assert "cl_khr_fp16" not in code
    assert ("cl_khr_fp64" in code) == (target == "double")


@pytest.mark.parametrize(
    "call,reason",
    (
        ("__cgl_convert_double_sat_rtn(1)", "integer destination"),
        ("__cgl_convert_long_rte(1, 2)", "one numeric operand"),
        ("__cgl_convert_float_rtp(true)", "one numeric operand"),
        ("__cgl_convert_long_sat_rtx(1)", "no native"),
    ),
)
def test_unsupported_conversion_forms_are_refused(tmp_path, call, reason):
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        _convert(tmp_path, f"values[0] = float({call});")
