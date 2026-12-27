"""C's pointer notation on buffers and arrays is indexing in the languages without pointers.

``params->count``, ``*(out + i)``, ``*hist`` and ``(data + n)[i]`` name elements of kernel buffers. SPIR-V output
refused them, and HLSL, Rust, Slang and WGSL output wrote some or all of them as they were, which their compilers
reject.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

TARGETS = ["glsl", "hlsl", "rust", "slang", "spirv", "wgsl"]

BUFFERS = """
shader Dereferences {{
    struct P {{ int n; int w[4]; }}
    compute {{
        layout(local_size_x = 1) in;
        buffer int* x;
        buffer P* p;
        RWStructuredBuffer<int> o;
        void main() {{
            int i = int(gl_GlobalInvocationID.x);
            int a[2][3];
            a[1][2] = i;
            o[i] = {};
        }}
    }}
}}
"""


def translate(tmp_path, source, extension, target):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    ("expression", "element"),
    [
        ("*x", "x[0]"),
        ("*(x + i)", "x[i]"),
        ("*(i + x)", "x[i]"),
        ("*(x + i - 1)", "x[(i - 1)]"),
        ("(x + 1)[i]", "x[(1 + i)]"),
        ("*(&x[i] + 1)", "x[(i + 1)]"),
        ("*&x[i]", "x[i]"),
        ("p->n", "p[0].n"),
        ("(p + i)->n", "p[i].n"),
        ("(*p).n", "p[0].n"),
        ("(&p[i])->n", "p[i].n"),
        ("p->w[1]", "p[0].w[1]"),
        ("*(p->w + i)", "p[0].w[i]"),
        ("*p[i].w", "p[i].w[0]"),
        ("*(a[1] + 2)", "a[1][2]"),
        ("*(*(a + 1))", "a[1][0]"),
    ],
)
def test_a_dereference_is_the_element_it_designates(tmp_path, expression, element):
    code = translate(tmp_path, BUFFERS.format(expression), "cgl", "wgsl")
    assert f"o[i] = {element};" in code


@pytest.mark.parametrize("target", TARGETS)
def test_every_target_indexes(tmp_path, target):
    code = translate(
        tmp_path,
        BUFFERS.format("*x + (p + 1)->w[i] + *(p->w + 1) + *(a[1] + 2)"),
        "cgl",
        target,
    )
    assert "->" not in re.sub(r"\) -> ", "", code)
    if validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log + code


def test_pointer_arithmetic_of_a_pointer_variable_is_left_alone(tmp_path):
    source = """
    __device__ int second(int *q) { return *(q + 1); }
    __global__ void k(int *x, int *o) { int *q = x + 2; o[0] = *(q + 1) + second(x); }
    """
    code = translate(tmp_path, source, "cu", "cuda")
    assert "return *(q + 1);" in code and "*(q + 1) + second(x)" in code


KERNELS = {
    "cu": (
        """
struct Params { int count; int scale[3]; };
extern "C" __global__ void k(int *out, const int *in, Params *params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int local[4];
    *(local + 1) = params->scale[1];
    local[2] = (params + 1)->count;
    *(out + i) = *in + (in + 1)[i] * *(local + 1) + *(params->scale + 2) + local[2];
    (params + 2)->scale[i] = (*params).count + i;
}
"""
    ),
    "cl": (
        """
typedef struct { int count; int scale[3]; } Params;
__kernel void k(__global int *out, __global const int *in, __global Params *params) {
    int i = get_global_id(0);
    int local_[4];
    *(local_ + 1) = params->scale[1];
    local_[2] = (params + 1)->count;
    *(out + i) = *in + (in + 1)[i] * *(local_ + 1) + *(params->scale + 2) + local_[2];
    (params + 2)->scale[i] = (*params).count + i;
}
"""
    ),
    "metal": (
        """
#include <metal_stdlib>
using namespace metal;
struct Params { int count; int scale[3]; };
kernel void k(device int *out [[buffer(0)]], const device int *in [[buffer(1)]],
              device Params *params [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    int i = id;
    int local[4];
    *(local + 1) = params->scale[1];
    local[2] = (params + 1)->count;
    *(out + i) = *in + (in + 1)[i] * *(local + 1) + *(params->scale + 2) + local[2];
    (params + 2)->scale[i] = (*params).count + i;
}
"""
    ),
}
KERNELS["hip"] = KERNELS["cu"]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("extension", ["cu", "hip", "cl", "metal"])
def test_c_kernels_read_and_write_the_elements(tmp_path, extension, target):
    code = translate(tmp_path, KERNELS[extension], extension, target)
    if not (
        validators.available(target)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"no {target} compiler is installed")
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    params = [7, 1, 2, 3, 40, 5, 6, 8, 0, 0, 0, 0]
    out, _in, params = run_compute(
        tmp_path, binary, [("i", [0, 0, 0]), ("i", [100, 1, 2, 3]), ("i", params)]
    )
    # 100 + in[1 + i] * scale[1] + scale[2] + params[1].count
    assert out == [145, 147, 149]
    assert params == [7, 1, 2, 3, 40, 5, 6, 8, 0, 7, 8, 9]
