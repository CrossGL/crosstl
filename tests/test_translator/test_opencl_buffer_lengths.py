"""The length of a buffer in OpenCL C output is a kernel argument that the host sets."""

import re

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .test_codegen.opencl_check import translate


def _hlsl(body, helpers=""):
    return f"""struct Item {{ float3 p; float w; }};
StructuredBuffer<Item> items : register(t0);
RWStructuredBuffer<uint> o : register(u0);
{helpers}
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{ {body} }}
"""


def _kernel_arguments(code):
    return re.search(r"__kernel .*?void \w+\((.*)\) \{", code).group(1)


def test_the_length_and_the_stride_of_a_structured_buffer(tmp_path):
    code = translate(
        tmp_path,
        _hlsl("uint n, s; items.GetDimensions(n, s); o[0] = n * s;"),
        "probe.hlsl",
    )
    assert _kernel_arguments(code).endswith(", uint items_length")
    assert "n = items_length, s = (uint)sizeof(Item)" in code


def test_a_function_that_asks_for_the_length_gets_the_argument(tmp_path):
    helper = "uint count() { uint n, s; items.GetDimensions(n, s); return n; }"
    code = translate(tmp_path, _hlsl("o[0] = count();", helper), "probe.hlsl")
    assert _kernel_arguments(code).count("items_length") == 1
    assert "count(items, items_length)" in code


def test_the_length_method_of_glsl_and_a_name_the_program_uses(tmp_path):
    source = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float data[]; };
layout(std430, binding = 1) buffer B { int o[]; };
void main() { int a_length = 3; o[0] = data.length() + a_length; }
"""
    code = translate(tmp_path, source, "probe.comp")
    assert _kernel_arguments(code).endswith(", uint a_length_2")
    assert "((int)(a_length_2))" in code


def test_the_length_of_a_buffer_parameter_is_refused(tmp_path):
    source = """shader main {
    uint count(StructuredBuffer<float> values) { return buffer_dimensions(values); }
    compute {
        StructuredBuffer<float> a @ binding(0);
        RWStructuredBuffer<uint> o @ binding(1);
        void main() { o[0] = count(a); }
    }
}
"""
    with pytest.raises(OpenCLLoweringRefused, match="no argument of the kernel"):
        translate(tmp_path, source, "probe.cgl")


def test_sixteen_bit_kernel_arguments_are_passed_by_value(tmp_path):
    source = """kernel void probe(constant ushort& n [[buffer(1)]], constant half& h [[buffer(2)]],
    device float* o [[buffer(0)]]) { o[0] = float(n) + float(h); }
"""
    code = translate(tmp_path, source, "probe.metal")
    assert "ushort n, half h" in _kernel_arguments(code)
    assert "cl_khr_fp16" in code
