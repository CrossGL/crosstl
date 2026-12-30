"""Scope OpenCL C contraction control to the functions that require it."""

import pytest

from crosstl.translator.codegen.opencl_codegen import OpenCLLoweringRefused

from .opencl_check import translate

_OFF = "#pragma OPENCL FP_CONTRACT OFF"


def test_opencl_switches_in_helpers_and_kernels(tmp_path):
    source = """
    #pragma OPENCL FP_CONTRACT OFF
    float separate(float a, float b, float c) { return a * b + c; }
    #pragma OPENCL FP_CONTRACT ON
    float normal(float a, float b, float c) { return a * b + c; }

    kernel void fixed(global float *p) {
    #pragma OPENCL FP_CONTRACT OFF
        float x = p[0];
        p[1] = x * p[2] + p[3];
    }
    kernel void other(global float *p) {
        float x = p[0];
        p[1] = x * p[2] + p[3];
    }
    """
    code = translate(tmp_path, source, "source.cl")
    assert code.count("FP_CONTRACT") == 2
    assert f"float separate(float a, float b, float c) {{ {_OFF} return" in code
    assert "float normal(float a, float b, float c) { return" in code
    assert f"void fixed(__global float* p) {{ {_OFF} float x" in code
    assert "void other(__global float* p) { float x" in code


@pytest.mark.parametrize(
    "helper",
    [
        "@precise float calc(float a, float b) { return a * b + a; }",
        "float calc(float a @precise, float b) { return a * b + a; }",
        """float calc(float a, float b) {
            float result = a;
            if (a < b) {
                float product @precise = a * b;
                result = product + a;
            }
            return result;
        }""",
    ],
)
def test_helper_declarations_do_not_change_the_next_function(tmp_path, helper):
    code = translate(
        tmp_path,
        helper + "\nfloat other(float a, float b) { return a * b + b; }",
        "helper.cgl",
    )
    assert code.count("FP_CONTRACT") == 1
    assert f"float calc(float a, float b) {{ {_OFF}" in code
    assert "float other(float a, float b) { return" in code


def test_stage_places_the_pragma_before_all_declarations(tmp_path):
    source = """
    shader Test {
        compute {
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            RWStructuredBuffer<float> o;
            void main() {
                float a = o[0];
                float b = o[1];
                float first @precise = a * b;
                float second @precise = first + o[2];
                o[3] = second;
            }
        }
    }"""
    code = translate(tmp_path, source, "stage.cgl")
    assert code.count("FP_CONTRACT") == 1
    assert f") {{ {_OFF} float a" in code.split("__kernel", 1)[1]


@pytest.mark.parametrize("attribute", ["@other", "@precise(1)", "@precise @other"])
def test_unknown_local_attributes_still_refuse(tmp_path, attribute):
    with pytest.raises(OpenCLLoweringRefused, match="has attributes"):
        translate(
            tmp_path,
            f"float bad(float x) {{ float y {attribute} = x * x; return y; }}",
            "bad.cgl",
        )
