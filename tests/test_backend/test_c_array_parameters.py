"""An array parameter of C and C++ is a pointer to the caller's elements, so what a function writes stays there.

CUDA, HIP and OpenCL C functions had theirs imported by value, which lost the writes. The programs below were run on
GLSL, HLSL, WGSL, Slang and SPIR-V.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser

_SUFFIX = {"cuda": ".cu", "hip": ".hip", "opencl": ".cl"}
_HEADER = {
    "cuda": "#include <cuda_runtime.h>\n",
    "hip": "#include <hip/hip_runtime.h>\n",
}


def _import(tmp_path, language, functions, body, target="cgl"):
    text = f"""{functions}
KERNEL void run(GLOBAL float* o) {{
  float a[3] = {{0.0f, 0.0f, 0.0f}};
  float longer[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  float grid[2][3] = {{{{0.0f, 0.0f, 0.0f}}, {{0.0f, 0.0f, 0.0f}}}};
  {body}
  o[0] = a[0] + longer[0] + grid[0][0];
}}
"""
    opencl = language == "opencl"
    text = text.replace("KERNEL", "__kernel" if opencl else "__global__")
    text = text.replace("GLOBAL ", "__global " if opencl else "")
    text = text.replace("FN ", "" if opencl else "__device__ ")
    path = tmp_path / f"program{_SUFFIX[language]}"
    path.write_text(_HEADER.get(language, "") + text)
    return crosstl.translate(str(path), backend=target, format_output=False)


languages = pytest.mark.parametrize("language", sorted(_SUFFIX))


@languages
@pytest.mark.parametrize(
    "write",
    ["v[0] = 2.0f;", "v[1] += 2.0f;", "++v[2];", "float* p = &v[1]; *p = 2.0f;"],
)
def test_a_written_array_is_inout(tmp_path, language, write):
    imported = _import(
        tmp_path, language, f"FN void fill(float v[3]) {{ {write} }}", "fill(a);"
    )
    assert "void fill(inout array<f32, 3> v)" in imported


@languages
def test_a_write_through_another_function_counts(tmp_path, language):
    imported = _import(
        tmp_path,
        language,
        "FN void fill(float v[3]) { v[0] = 2.0f; }\nFN void outer(float w[3]) { fill(w); }",
        "outer(a);",
    )
    assert "void outer(inout array<f32, 3> w)" in imported


@languages
def test_an_array_that_is_only_read_stays_a_value(tmp_path, language):
    imported = _import(
        tmp_path,
        language,
        "FN float total(const float v[3]) { return v[0] + v[1]; }\n"
        "FN float again(float v[3]) { return total(v); }",
        "a[0] = total(a) + again(a);",
    )
    assert "f32 total(array<f32, 3> v)" in imported
    assert "f32 again(array<f32, 3> v)" in imported


@languages
def test_an_array_of_arrays_is_inout(tmp_path, language):
    imported = _import(
        tmp_path,
        language,
        "FN void fill(float m[2][3]) { m[1][2] = 2.0f; }",
        "fill(grid);",
    )
    assert "void fill(inout array<array<f32, 3>, 2> m)" in imported


def test_expanded_array_dimensions_can_be_separated_by_spaces():
    source = """
    __device__ void put(short m[2][3]) { m[1][1] = 8; }
    __device__ short get(short m[2][3]) { return m[1][1]; }
    __global__ void run(int* o) {
        short a[2][3] = {{1, 2, 3}, {4, 5, 6}};
        put(a);
        o[0] = get(a);
    }
    """
    program = CudaParser(CudaLexer(source).tokenize()).parse()
    # Specializing a template for a local alias can leave spaces between the extents.
    for function in program.functions:
        function.params[0].vtype = "short[2] [3]"
    imported = CudaToCrossGLConverter().generate(program)
    assert "void put(inout array<array<i16, 3>, 2> m)" in imported
    assert "i16 get(array<array<i16, 3>, 2> m)" in imported


@languages
def test_an_array_without_a_length_takes_the_one_its_calls_pass(tmp_path, language):
    fill = "FN void fill(float v[], int n) { v[n] = 2.0f; }"
    imported = _import(tmp_path, language, fill, "fill(a, 1); fill(a, 2);")
    assert "void fill(inout array<f32, 3> v, i32 n)" in imported
    imported = _import(tmp_path, language, fill, "fill(a, 1); fill(longer, 2);")
    assert "void fill(ptr<f32> v, i32 n)" in imported


@languages
@pytest.mark.parametrize("argument", ["longer", "a + 0", "&a[0]"])
def test_other_arguments_make_it_the_pointer_it_is(tmp_path, language, argument):
    imported = _import(
        tmp_path,
        language,
        "FN void fill(float v[3]) { v[0] = 2.0f; }",
        f"fill({argument});",
    )
    assert "void fill(ptr<f32> v)" in imported


@languages
def test_glsl_passes_the_array_back(tmp_path, language):
    text = _import(
        tmp_path,
        language,
        "FN void fill(float v[3]) { v[0] = 2.0f; }",
        "fill(a);",
        "opengl",
    )
    assert "void fill(inout float v[3])" in text


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_shared_memory_and_struct_members(tmp_path, language):
    imported = _import(
        tmp_path,
        language,
        "struct Pack { float q[3]; };\n"
        "FN void fill(float v[3]) { v[0] = 2.0f; }\nFN void set(float v[3]) { v[0] = 2.0f; }",
        "__shared__ float s[3]; fill(s); Pack p; set(p.q); a[1] = s[0] + p.q[0];",
    )
    assert "void fill(ptr<f32> v)" in imported
    assert "void set(inout array<f32, 3> v)" in imported
