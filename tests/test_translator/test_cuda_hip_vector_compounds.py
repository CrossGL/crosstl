"""Whole-vector compound stores must form their destination once, as in OpenCL C."""

import shutil
import subprocess
from pathlib import Path

import pytest

import crosstl

KERNEL = """
__kernel void run(__global float *result) {
    float2 a[3];
    a[0] = (float2)(1, 2);
    a[1] = (float2)(3, 4);
    a[2] = (float2)(7, 8);
    __private float2 *t = a;
    int i = 0;
    *t++ += (float2)(5, 6);
    float cgl_destination = 2.0f;
    a[i++] *= cgl_destination;
    result[0] = a[0].x;
    result[1] = a[0].y;
    result[2] = a[1].x;
    result[3] = a[1].y;
    result[4] = i;
    result[5] = t->x;
}
"""


def translate(tmp_path, backend, source):
    path = tmp_path / "vectors.cl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_pointer_and_index_advance_once(tmp_path, backend):
    code = translate(tmp_path, backend, KERNEL)
    assert code.count("t++") == 1
    assert code.count("i++") == 1
    assert "cgl_float2_add(" in code
    assert "cgl_float2_mul_scalar(" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_generated_stores_keep_the_next_vector_intact(tmp_path, backend):
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs a C++ compiler")
    code = translate(tmp_path, backend, KERNEL)
    declarations = Path(__file__).parent / "cuda_hip_cpu_driver"
    host = tmp_path / "host.cpp"
    host.write_text(
        '#include "device.h"\n'
        + "\n".join(
            line for line in code.splitlines() if not line.startswith("#include")
        )
        + """
int main() {
    float values[7] = {0, 0, 0, 0, 0, 0, 99};
    run(values);
    const float expected[] = {12, 16, 3, 4, 1, 3, 99};
    for (int n = 0; n < 7; ++n)
        if (values[n] != expected[n]) return n + 1;
    return 0;
}
"""
    )
    binary = tmp_path / "run"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(declarations), str(host), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    "operator", ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
)
def test_integral_compounds_do_not_repeat_the_index(tmp_path, backend, operator):
    source = """
    __kernel void run(__global uint2 *a) {
        int index = 2;
        a[--index] OP (uint2)(1, 2);
    }
    """
    code = translate(tmp_path, backend, source.replace("OP", operator))
    assert code.count("--index") == 1
    assert "cgl_uint2_" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_ordinary_compound_operators_need_no_temporary(tmp_path, backend):
    source = """
    __kernel void run(__global float2 *a, __global float *b) {
        int i = 1;
        a[i] += (float2)(1, 2);
        b[i++] *= 3.0f;
    }
    """
    code = translate(tmp_path, backend, source)
    assert "a[i] = cgl_float2_add(a[i]," in code
    assert "b[i++] *= 3.0f;" in code
    assert "cgl_destination" not in code
