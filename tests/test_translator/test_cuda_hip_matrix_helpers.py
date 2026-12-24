"""The matrix structures and functions of CUDA and HIP output (:mod:`crosstl.translator.codegen.cuda_matrix_helpers`).

Every CUDA and HIP program carried 3,500 lines of matrix definitions, with or without a matrix. ``determinant``,
``outerProduct`` and ``matrixCompMult`` were refused, and a matrix plus a scalar, a scalar over a matrix, a matrix
over a matrix, ``++`` and ``==`` did not compile. The definitions are plain C++, so the test runs the translated
kernel on the host with a stand-in for the CUDA and HIP headers and compares it with GLSL's values.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.cuda_matrix_helpers import (
    MATRIX_HELPERS_MARKER,
    insert_matrix_helpers,
)

PROGRAM = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float a[]; };
void main() {
    mat3 y = mat3(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    a[9] = determinant(y);
    a[10] = inverse(y)[0][1];
    a[11] = matrixCompMult(y, y)[0][1];
    a[12] = outerProduct(vec3(1.0, 2.0, 3.0), vec2(4.0, 5.0))[1][2];
    a[13] = determinant(mat2(a[0], a[1], a[2], a[3]));
    mat4 q = mat4(2.0);
    q[3][0] = 5.0; q[0][3] = 3.0; q[1][2] = 7.0;
    a[14] = determinant(q);
    mat3 s = y + 1.0;
    a[15] = s[0][1];
    s = 2.0 - s;
    a[16] = s[2][2];
    s /= 2.0;
    s = 1.0 / (1 + y);
    a[17] = s[1][0];
    s = y / (y * 4.0);
    a[18] = s[2][1];
    s -= 0.25;
    a[19] = s[0][0];
    mat3 before = s++;
    --before;
    a[20] = s[1][1] + before[1][1];
    s /= s;
    a[21] = s[0][2];
    a[22] = (transpose(y) * y)[0][1];
    a[23] = (y * y)[2][1];
}
"""
FIRST = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 9.0]
# The values glslang's own SPIR-V computes.
EXPECTED = [
    *(-3.0, 1.5, 2.25, 15.0, -0.5, -44.0, 2.5, -8.0, 1 / 3.5),
    *(0.25, 0.0, 0.0, 1.0, 14.0, 60.0),
]
# What the translated kernels use of the CUDA and HIP headers, for one thread.
HOST = """
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#define __host__
#define __device__
#define __global__
#define __launch_bounds__(threads)
typedef unsigned int uint;
#define VECTORS(T) \\
    struct T##2 { T x, y; }; struct T##3 { T x, y, z; }; struct T##4 { T x, y, z, w; }; \\
    inline T##2 make_##T##2(T x, T y) { return {x, y}; } \\
    inline T##3 make_##T##3(T x, T y, T z) { return {x, y, z}; } \\
    inline T##4 make_##T##4(T x, T y, T z, T w) { return {x, y, z, w}; }
VECTORS(float)
VECTORS(double)
VECTORS(int)
VECTORS(uint)
inline float __uint_as_float(uint word) { float value; std::memcpy(&value, &word, 4); return value; }
inline uint __float_as_uint(float value) { uint word; std::memcpy(&word, &value, 4); return word; }
static const uint3 threadIdx = {0, 0, 0}, blockIdx = {0, 0, 0}, blockDim = {1, 1, 1};
"""


def run_on_host(tmp_path, code, buffers):
    """Run the kernel ``compute_main`` of ``code`` once as C++ and return the float ``buffers`` afterwards, by name."""
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler is installed")
    lines = ["int main() {"]
    arrays = {name: f"data{index}" for index, name in enumerate(buffers)}
    for name, values in buffers.items():
        numbers = ", ".join(f"{float(value)!r}f" for value in values)
        lines.append(f"    static float {arrays[name]}[] = {{{numbers}}};")
        lines.append(
            f"    {name} = reinterpret_cast<decltype({name})>({arrays[name]});"
        )
    lines.append("    compute_main();")
    for array in arrays.values():
        lines.append(f'    for (float value : {array}) {{ printf("%.9g\\n", value); }}')
    source, binary = tmp_path / "host.cpp", tmp_path / "host"
    program = re.sub(r"^#include .*$", "", code, flags=re.MULTILINE)
    source.write_text("\n".join([HOST, program, *lines, "}\n"]), encoding="utf-8")
    # The C++ headers of Windows declare M_PI and the other constants of C only on request.
    options = ["-std=c++17", "-D_USE_MATH_DEFINES"]
    command = [compiler, *options, str(source), "-o", str(binary)]
    build = subprocess.run(command, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    printed = iter(result.stdout.split())
    return {
        name: [float(next(printed)) for _ in values] for name, values in buffers.items()
    }


def translate(tmp_path, source, backend):
    path = tmp_path / "program.comp"
    path.write_text(source.strip() + "\n", encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_matrix_functions_and_operators_compute_the_glsl_values(tmp_path, backend):
    code = translate(tmp_path, PROGRAM, backend)
    result = run_on_host(tmp_path, code, {"a_2.a": FIRST + [0.0] * len(EXPECTED)})
    assert result["a_2.a"] == pytest.approx(FIRST + EXPECTED, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_program_gets_only_the_definitions_it_needs(tmp_path, backend):
    source = """
    #version 450
    layout(local_size_x = 1) in;
    layout(std430, binding = 0) buffer A { float a[]; };
    void main() { %s }
    """
    code = translate(tmp_path, source % "a[0] = a[1] * 2.0;", backend)
    assert "CGL_COLUMNS" not in code and "_column" not in code
    assert MATRIX_HELPERS_MARKER not in code

    body = "mat2x3 m = mat2x3(a[0]); vec3 v = m * vec2(a[1]); a[0] = v.x;"
    code = translate(tmp_path, source % body, backend)
    assert re.findall(r"^struct (\w+x\w) ", code, re.MULTILINE) == ["float2x3"]
    assert "inverse(" not in code and "determinant(" not in code

    # A transpose and a product have types that the program need not name.
    body = "mat2x3 m = mat2x3(a[0]); a[0] = (transpose(m) * m)[0][0];"
    code = translate(tmp_path, source % body, backend)
    assert set(re.findall(r"^struct (\w+x\w) ", code, re.MULTILINE)) == {
        "float2x2",
        "float2x3",
        "float3x2",
        "float3x3",
    }


def test_a_user_function_named_like_a_matrix_function_is_renamed(tmp_path):
    source = """
    shader S {
        float determinant(mat2 m) { return m[0][0]; }
        compute {
            buffer float* outp;
            void main() { outp[0] = determinant(mat2(3.0)); }
        }
    }
    """
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert not re.search(r"\bdeterminant\(", code)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_matrix_results_have_types(tmp_path, backend):
    # asuint needs the type of its operand, and .y that of the product.
    source = """
    shader S {
        compute {
            buffer uint* outp;
            void main() {
                mat3 m = mat3(asfloat(outp[0]));
                mat2x3 n = mat2x3(m);
                outp[1] = asuint(determinant(m));
                outp[2] = asuint((outerProduct(m[0], n[1].xy) * 2.0)[1].x);
                outp[3] = asuint((n * vec2(1.0, 2.0)).z);
                outp[4] = asuint((vec3(1.0) * n).y);
                outp[5] = asuint(transpose(n)[2].x + (n * transpose(n))[2].z);
                outp[6] = asuint((1.0 / m)[1].x);
            }
        }
    }
    """
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert code[code.index("compute_main") :].count("__float_as_uint(") == 6
    assert ".column(2).z" in code


@pytest.mark.parametrize("backend, extension", [("cuda", "cu"), ("hip", "hip")])
def test_the_importers_leave_out_the_matrix_functions(tmp_path, backend, extension):
    source = """
    shader S {
        compute {
            buffer float* outp;
            void main() {
                mat3 m = mat3(outp[0]);
                m += 1.0;
                m = matrixCompMult(1.0 - m, inverse(transpose(m)));
                m++;
                outp[1] = determinant(m) + dot(outerProduct(vec3(1.0), vec3(2.0)) / m * vec3(3.0), vec3(1.0));
                outp[2] = m == mat3(2.0) ? 1.0 : 0.0;
            }
        }
    }
    """
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "CGL_SCALAR" in code
    path = tmp_path / f"program.{extension}"
    path.write_text(code, encoding="utf-8")
    crossgl = crosstl.translate(str(path), backend="crossgl", format_output=False)
    assert "CGL_" not in crossgl
    assert "operator" not in crossgl
    for call in ("matrixCompMult(", "determinant(", "outerProduct(", "inverse("):
        assert crossgl.count(call) == 1, crossgl


def test_text_without_the_marker_is_unchanged():
    assert insert_matrix_helpers("float2x2 m;\n") == "float2x2 m;\n"
