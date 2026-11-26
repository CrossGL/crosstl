"""CrossGL to OpenCL C: the OpenCL C 3.0 generator writes compute kernels or refuses with a typed diagnostic."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen import get_backend
from crosstl.translator.codegen.opencl_codegen import OpenCLLoweringRefused
from crosstl.translator.codegen.opencl_names import cl_name

CLANG = shutil.which("clang")
OPENCL_FLAGS = (
    "-x",
    "cl",
    "-cl-std=CL3.0",
    "-target",
    "spir64",
    "-Xclang",
    "-finclude-default-header",
    "-fsyntax-only",
)


def _translate(tmp_path, source, name="probe.cgl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="opencl", format_output=False)


def _compiles(tmp_path, code):
    """Check ``code`` with Clang's OpenCL C 3.0 front end when Clang is installed."""
    if CLANG is None:
        return
    path = tmp_path / "translated.cl"
    path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [CLANG, *OPENCL_FLAGS, str(path)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr + code


def _kernel(body, declarations="", program=""):
    return f"""
shader Probe {{
{program}
    compute {{
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
{declarations}
        void main() {{
{body}
        }}
    }}
}}
"""


def test_the_backend_is_registered_for_cl_files():
    spec = get_backend("opencl")
    assert spec.name == "opencl"
    assert ".cl" in spec.file_extensions
    assert get_backend("cl").name == "opencl"


def test_a_compute_stage_becomes_a_kernel_with_buffer_and_value_arguments(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n            y[i] = a * x[i] + y[i];",
            "        buffer readonly float* x;\n        buffer float* y;\n        uniform float a;",
        ),
    )
    assert (
        "__kernel __attribute__((reqd_work_group_size(8, 1, 1))) void compute_main("
        "__global const float* x, __global float* y, float a)" in code
    )
    assert "uint i = ((uint)(get_global_id(0)));" in code
    _compiles(tmp_path, code)


def test_workgroup_arrays_are_kernel_locals_and_barriers_fence_both_spaces(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint l = gl_LocalInvocationID.x;\n"
            "            tile[l] = data[gl_GlobalInvocationID.x];\n"
            "            barrier();\n"
            "            data[gl_GlobalInvocationID.x] = tile[(l + 1u) % 8u];",
            "        buffer float* data;\n        shared float tile[8];",
        ),
    )
    assert "  __local float tile[8];" in code or "    __local float tile[8];" in code
    assert "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);" in code
    _compiles(tmp_path, code)


def test_a_function_that_reads_a_buffer_takes_it_as_an_argument(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n            outp[i] = twice(i);",
            "        buffer float* fin;\n        buffer float* outp;",
            program="    float load(uint i) { return fin[i]; }\n"
            "    float twice(uint i) { return load(i) * 2.0; }",
        ),
    )
    assert "float load(uint i, __global float* fin)" in code
    assert "float twice(uint i, __global float* fin)" in code
    assert "twice(i, fin)" in code
    _compiles(tmp_path, code)


def test_out_and_inout_parameters_are_pointers_to_the_callers_variables(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            int v = 1;\n            float w;\n            bump(v, w);\n"
            "            outp[gl_GlobalInvocationID.x] = float(v) + w;",
            "        buffer float* outp;",
            program="    void bump(inout int x, out float y) { x = x + 1; y = 2.0; }",
        ),
    )
    assert "void bump(int* x, float* y)" in code
    assert "(*x) = ((*x) + 1);" in code
    assert "bump(&v, &w);" in code
    _compiles(tmp_path, code)


def test_glsl_math_keeps_glsl_meaning(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n"
            "            vec4 v = vec4(fin[i], 2.0, -3.5, 0.25);\n"
            "            vec4 r = fract(v) + mod(v, 1.5) + inversesqrt(abs(v) + 1.0);\n"
            "            int k = abs(int(v.z));\n"
            "            outp[i] = r.x + r.w + float(k) + float(bitCount(uint(k)));",
            "        buffer float* fin;\n        buffer float* outp;",
        ),
    )
    assert "float4 cgl_fract_float4(float4 x) {\n    return x - floor(x);\n}" in code
    assert "return x - y * floor(x / y);" in code
    assert "rsqrt(" in code
    assert "((int)(abs(" in code
    assert "((int)(popcount(" in code
    _compiles(tmp_path, code)


def test_atomics_take_the_address_of_buffer_and_workgroup_values(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n"
            "            int old = atomicAdd(counts[i], 2);\n"
            "            uint t = atomicCompSwap(total, 0u, 3u);\n"
            "            counts[i] = old + int(t);",
            "        buffer int* counts;\n        shared uint total;",
        ),
    )
    assert "atomic_add(&counts[i], 2)" in code
    assert "atomic_cmpxchg(&total, 0u, 3u)" in code
    _compiles(tmp_path, code)


def test_vectors_structures_arrays_and_control_flow_compile(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n"
            "            float arr[3] = float[3](1.0, 2.0, 3.0);\n"
            "            Pair p = Pair(arr[1], vec2(fin[i], 0.5));\n"
            "            vec3 c = vec3(p.b, arr[2]);\n"
            "            int acc = 0;\n"
            "            for (int k = 0; k < N; k++) { if (k == 2) { continue; } acc += k; }\n"
            "            switch (acc) { case 4: acc = 1; break; default: acc = 2; }\n"
            "            while (acc > 0) { acc--; }\n"
            "            bool same = c.xy == p.b;\n"
            "            fin[i] = dot(c, c.zyx) + p.a + (same ? 1.0 : 0.0) + c[1];",
            "        buffer float* fin;",
            program="    struct Pair { float a; vec2 b; };\n    const int N = 4;",
        ),
    )
    assert "typedef struct Pair {" in code
    assert "__constant int N = 4;" in code
    assert "float arr[3] = {1.0f, 2.0f, 3.0f};" in code
    assert "((Pair){arr[1], ((float2)(fin[i], 0.5f))})" in code
    assert "(all(" in code
    _compiles(tmp_path, code)


def test_reserved_opencl_names_are_renamed(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            float global = 1.0;\n            outp[gl_GlobalInvocationID.x] = dot(global) + global;",
            "        buffer float* outp;",
            program="    float dot(float x) { return x * x; }",
        ),
    )
    assert "float dot_(float x)" in code
    assert "float global_ = 1.0f;" in code
    assert "dot_(global_)" in code
    _compiles(tmp_path, code)


@pytest.mark.parametrize(
    ("name", "renamed"),
    [
        ("as_value", "cgl_as_value"),
        ("__tmp", "cgl_tmp"),
        ("float4", "float4_"),
        ("x", "x"),
    ],
)
def test_names_in_built_in_families_take_a_prefix(name, renamed):
    assert cl_name(name) == renamed


@pytest.mark.parametrize(
    ("program", "body", "declarations", "reason"),
    [
        (
            "",
            "            outp[0] = 1.0;",
            "        buffer float* outp;\n        uniform mat2 m;",
            "matrix",
        ),
        ("", "            bvec2 b = bvec2(true, false);", "", "bool"),
        (
            "    float f(float x) { return x; }\n    float f(int x) { return 1.0; }",
            "            outp[0] = f(1.0);",
            "        buffer float* outp;",
            "overloaded",
        ),
        (
            "    float f(float x) { return f(x); }",
            "            outp[0] = f(1.0);",
            "        buffer float* outp;",
            "recursive",
        ),
        (
            "    struct S { vec3 a; float b; };",
            "            outp[0].b = 1.0;",
            "        buffer S* outp;",
            "3-lane",
        ),
        (
            "",
            "            outp[0] = undefinedCall(1.0);",
            "        buffer float* outp;",
            "undefinedCall",
        ),
        (
            "",
            "            outp[0] = 1.0;",
            "        buffer float* outp;\n        uniform bool flag;",
            "kernel argument",
        ),
    ],
)
def test_constructs_without_an_opencl_spelling_are_refused(
    tmp_path, program, body, declarations, reason
):
    with pytest.raises(Exception) as caught:
        _translate(tmp_path, _kernel(body, declarations, program=program))
    assert reason in str(caught.value)


def test_graphics_stages_are_refused(tmp_path):
    source = """
shader Probe {
    vertex {
        void main() { gl_Position = vec4(0.0); }
    }
}
"""
    with pytest.raises(OpenCLLoweringRefused, match="compute kernels only"):
        _translate(tmp_path, source)
