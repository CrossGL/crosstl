"""CrossGL to OpenCL C: the OpenCL C 3.0 generator writes compute kernels or refuses with a typed diagnostic."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.OpenCL.target_lowering import OpenCLTargetUnsupportedError
from crosstl.translator.codegen import get_backend
from crosstl.translator.codegen.opencl_codegen import OpenCLLoweringRefused
from crosstl.translator.codegen.opencl_names import cl_name
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError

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


def test_a_native_kernel_does_not_define_an_unused_prototype(tmp_path):
    code = _translate(
        tmp_path,
        """
        int unused(int value);
        int twice(int value) { return value * 2; }
        kernel void run(global int *outp) { outp[0] = twice(9); }
        """,
        "helpers.cl",
    )
    assert "unused" not in code
    assert "twice(9)" in code
    _compiles(tmp_path, code)


def test_a_native_kernel_still_refuses_a_called_prototype(tmp_path):
    with pytest.raises(OpenCLTargetUnsupportedError, match="missing"):
        _translate(
            tmp_path,
            """
            int missing(int value);
            int twice(int value) { return missing(value) * 2; }
            kernel void run(global int *outp) { outp[0] = twice(9); }
            """,
            "missing.cl",
        )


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


def test_vectors_of_bool_are_integer_lanes(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            """
            vec3 a = v[0].xyz;
            vec3 b = v[1].xyz;
            bvec3 below = lessThan(a, b);
            bvec3 made = bvec3(true, below.z, v[0].w > 0.0);
            below.y = a.x > b.x;
            bvec3 joined = not(below) && made;
            dvec3 wide = dvec3(a);
            if (any(joined) || all(isnan(a)) || any(greaterThan(wide, dvec3(b)))) {
                v[2] = vec4(mix(a, b, below) + vec3(made), v[0][1] + float(below.x));
            }
            v[3] = vec4(mix(wide, dvec3(b), joined), 1.0);""",
            "        buffer vec4* v;",
        ),
    )
    assert "int3 below = (a < b);" in code
    assert "(true ? -1 : 0), ((below.z != 0) ? -1 : 0)" in code
    assert "below.y = ((a.x > b.x) ? -1 : 0);" in code
    assert "convert_float3(-(made))" in code
    assert "select(a, b, below)" in code
    assert "convert_long3(joined)" in code
    _compiles(tmp_path, code)


def test_math_functions_keep_their_opencl_names(tmp_path):
    unary = (
        "exp10 log10 cbrt expm1 log1p erf erfc lgamma tgamma sinpi cospi rint".split()
    )
    binary = "fmin fmax fdim hypot nextafter copysign remainder".split()
    lines = [f"v[1] = v[1] + {name}(v[0]) + {name}(v[0].x);" for name in unary]
    lines += [f"v[1] = v[1] + {name}(v[0], v[1].x);" for name in binary]
    code = _translate(tmp_path, _kernel("\n".join(lines), "        buffer vec4* v;"))
    for name in unary + binary:
        assert f"{name}(v[0]" in code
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
    assert (
        "atomic_fetch_add_explicit((volatile __global atomic_int*)&counts[i], 2, "
        "memory_order_relaxed, memory_scope_device)" in code
    )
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
            "        buffer float* outp;\n        uniform textureCube cube;",
            "textureCube",
        ),
        (
            "    float f(float x) { return f(x); }",
            "            outp[0] = f(1.0);",
            "        buffer float* outp;",
            "recursive",
        ),
        (
            "",
            "            outp[0] = undefinedCall(1.0);",
            "        buffer float* outp;",
            "undefinedCall",
        ),
    ],
)
def test_constructs_without_an_opencl_spelling_are_refused(
    tmp_path, program, body, declarations, reason
):
    with pytest.raises(Exception) as caught:
        _translate(tmp_path, _kernel(body, declarations, program=program))
    assert reason in str(caught.value)


def test_boolean_vectors_of_a_buffer_are_words(tmp_path):
    body = "            if (any(flags[1])) flags[0] = bvec2(flags[1].y, true);"
    code = _translate(tmp_path, _kernel(body, "        buffer bvec2* flags;"))
    assert "__global uint2* flags" in code
    assert "flags[1] != " in code
    _compiles(tmp_path, code)


def test_graphics_stages_are_refused(tmp_path):
    source = """
shader Probe {
    vertex {
        void main() { gl_Position = vec4(0.0); }
    }
    fragment {
        vec4 main() { return vec4(1.0); }
    }
}
"""
    with pytest.raises(StageUnsupportedError) as raised:
        _translate(tmp_path, source)
    assert raised.value.stages == ("fragment", "vertex")
    assert raised.value.missing_capabilities == (
        "opencl.stage.fragment",
        "opencl.stage.vertex",
    )


def test_a_program_without_a_kernel_is_a_library_of_functions(tmp_path):
    code = _translate(
        tmp_path,
        """
shader Library {
    float twice(float value) {
        return value * 2.0;
    }
}
""",
    )
    assert "float twice(float value)" in code
    assert "__kernel" not in code
    _compiles(tmp_path, code)


def test_every_compute_stage_is_a_kernel_of_the_program(tmp_path):
    code = _translate(
        tmp_path,
        """
shader Program {
    const int GROUP = 4;
    float scale(float value) {
        return value * 3.0;
    }
    compute first {
        layout(local_size_x = GROUP, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            data[i] = scale(data[i]);
        }
    }
    compute second {
        layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        buffer int* counts;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            counts[i] = int(scale(data[i]));
        }
    }
}
""",
    )
    assert code.count("float scale(float value) {") == 1
    assert (
        "__kernel __attribute__((reqd_work_group_size(4, 1, 1))) void first(__global float* data)"
        in code
    )
    assert (
        "__kernel __attribute__((reqd_work_group_size(2, 1, 1))) void second(__global float* data, "
        "__global int* counts)" in code
    )
    _compiles(tmp_path, code)


def test_two_compute_stages_that_need_two_definitions_of_a_function_are_refused(
    tmp_path,
):
    source = """
shader Program {
    compute first {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        float load() { return data[0]; }
        void main() { data[1] = load(); }
    }
    compute second {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* data;
        float load() { return float(data[0]); }
        void main() { data[1] = int(load()); }
    }
}
"""
    with pytest.raises(OpenCLLoweringRefused, match="two compute stages"):
        _translate(tmp_path, source)


def test_buffer_pointer_parameters_keep_their_address_space(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            uint i = gl_GlobalInvocationID.x;\n"
            "            store(outp, int(i), load(inp, int(i)) + 1.0);",
            "        buffer float* inp;\n        buffer float* outp;",
            program=(
                "    float load(buffer float* values, int i) { return values[i]; }\n"
                "    void store(buffer float* values, int i, float v) { values[i] = v; }"
            ),
        ),
    )
    assert "float load(__global float* values, int i)" in code
    assert "void store(__global float* values, int i, float v)" in code
    assert "store(outp, ((int)(i)), (load(inp, ((int)(i))) + 1.0f));" in code
    _compiles(tmp_path, code)


def test_a_read_only_buffer_is_not_passed_to_a_writable_pointer(tmp_path):
    source = _kernel(
        "            store(inp, 0, 1.0);",
        "        readonly buffer float* inp;",
        program="    void store(buffer float* values, int i, float v) { values[i] = v; }",
    )
    with pytest.raises(OpenCLLoweringRefused, match="pointer argument of 'store'"):
        _translate(tmp_path, source)


def test_stage_inputs_that_name_a_work_item_value_read_its_function(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "            outp[gl_GlobalInvocationID[0]] = float(tid.y);",
            "        buffer float* outp;\n"
            "        uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;\n"
            "        uint3 tid @input @gl_LocalInvocationID;",
        ),
    )
    assert "void compute_main(__global float* outp)" in code
    assert "outp[((uint)(get_global_id(0)))]" in code
    assert "get_local_id(1)" in code
    _compiles(tmp_path, code)


def test_a_work_item_input_of_another_type_is_refused(tmp_path):
    source = _kernel(
        "            outp[0] = 1.0;",
        "        buffer float* outp;\n        int3 tid @input @gl_GlobalInvocationID;",
    )
    with pytest.raises(OpenCLLoweringRefused, match="the input 'tid' reads"):
        _translate(tmp_path, source)
