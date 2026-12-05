"""OpenCL C helper functions that take pointers, and prototypes of helpers the program defines.

A helper's private pointer parameter (``void split(float x, float* a, float* b)`` called as ``split(v, &a, &b)``),
``__global`` pointer parameter and ``__local`` pointer parameter import as CrossGL ``ptr<T>`` parameters, as CUDA's
do, and each generator lowers them as it lowers CUDA's: an ``inout`` value, a buffer with an element offset, or the
workgroup array the kernel passes. A call that a generator cannot lower, such as two parameters bound to one
variable, is refused by that generator with its typed diagnostic. A prototype of a helper the program defines is
left out of the CrossGL, which declares each function once at its definition; a prototype without a definition
is still refused.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.OpenCL.target_lowering import OpenCLTargetUnsupportedError
from crosstl.translator.codegen.directx_values import (
    DirectXPrivatePointerParameterError,
)

SPLIT = """
void split(float x, float* a, float* b) {
    *a = x;
    *b = x * 2.0f;
}
__kernel void probe(__global float* fin, __global float* outp) {
    uint i = get_global_id(0);
    float a;
    float b;
    split(fin[i], &a, &b);
    outp[i] = a + b;
}
"""

FORWARD = """
float twice(float x);
float quadruple(float x) {
    return twice(twice(x));
}
float twice(float x) {
    return x * 2.0f;
}
__kernel void probe(__global float* fin, __global float* outp) {
    uint i = get_global_id(0);
    outp[i] = quadruple(fin[i]);
}
"""

GLOBAL = """
void put(__global float* outp, uint i, float v) { outp[i] = v; }
float fetch(__global const float* fin, uint i) { return fin[i]; }
void put2(__global float* p, float v) { p[0] = v; p[1] = v; }
__kernel void probe(__global float* fin, __global float* outp) {
    uint i = get_global_id(0);
    put(outp, i, fetch(fin, i) * 2.0f);
    put2(outp + 2 * i, 1.0f);
}
"""

LOCAL = """
void stash(__local float* tile, uint l, float v) { tile[l] = v; }
float peek(__local const float* tile, uint l) { return tile[l]; }
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void probe(__global float* fin, __global float* outp) {
    __local float tile[64];
    uint i = get_global_id(0);
    uint l = get_local_id(0);
    stash(tile, l, fin[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    outp[i] = peek(tile, 63 - l);
}
"""

ALIASED = """
void split(float x, float* a, float* b) {
    *a = x;
    *b = *a * 2.0f;
}
__kernel void probe(__global float* fin, __global float* outp) {
    uint i = get_global_id(0);
    float a = 0.0f;
    split(fin[i], &a, &a);
    outp[i] = a;
}
"""

UNDEFINED = """
float twice(float x);
__kernel void probe(__global float* fin, __global float* outp) {
    uint i = get_global_id(0);
    outp[i] = twice(fin[i]);
}
"""

SOURCES = {
    "split": SPLIT,
    "forward": FORWARD,
    "global": GLOBAL,
    "local": LOCAL,
}


def translate(tmp_path, source, backend):
    path = tmp_path / "kernel.cl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def flat(code):
    return re.sub(r"\s+", " ", code)


def test_private_pointer_parameters_are_inout_values(tmp_path):
    crossgl = translate(tmp_path, SPLIT, "cgl")
    assert "void split(f32 x, ptr<f32> a, ptr<f32> b)" in crossgl
    assert "split(fin[i], (&a), (&b));" in crossgl
    hlsl = flat(translate(tmp_path, SPLIT, "directx"))
    assert (
        "void split(float x, inout float a, inout float b) { a = x; b = (x * 2.0); }"
        in hlsl
    )
    assert "split(fin[i], a, b);" in hlsl
    glsl = flat(translate(tmp_path, SPLIT, "opengl"))
    assert "void split(float x, inout float a, inout float b)" in glsl


def test_prototype_of_a_defined_helper_is_left_out(tmp_path):
    crossgl = translate(tmp_path, FORWARD, "cgl")
    assert crossgl.count("f32 twice(f32 x)") == 1
    assert "return (x * 2.0f);" in crossgl
    hlsl = flat(translate(tmp_path, FORWARD, "directx"))
    assert "float twice(float x) { return (x * 2.0); }" in hlsl
    assert "return twice(twice(x));" in hlsl


def test_prototype_without_a_definition_is_refused(tmp_path):
    with pytest.raises(OpenCLTargetUnsupportedError, match="twice"):
        translate(tmp_path, UNDEFINED, "directx")


def test_global_pointer_parameters_read_the_kernel_buffer(tmp_path):
    hlsl = flat(translate(tmp_path, GLOBAL, "directx"))
    assert (
        "void put(RWStructuredBuffer<float> outp, int64_t outp_offset, uint i, float v) "
        "{ outp[uint((outp_offset + i))] = v; }"
    ) in hlsl
    assert "put2(outp, int64_t((2 * i)), 1.0);" in hlsl
    glsl = flat(translate(tmp_path, GLOBAL, "opengl"))
    assert "outp[(p_offset + 1)] = v;" in glsl
    assert "put2_glsl_p_outp_float(1.0, int((2 * i)));" in glsl


def test_local_pointer_parameters_address_the_kernel_workgroup_array(tmp_path):
    hlsl = flat(translate(tmp_path, LOCAL, "directx"))
    assert "groupshared float probe_tile[64];" in hlsl
    assert "probe_tile[uint((tile_offset + l))] = v;" in hlsl
    metal = flat(translate(tmp_path, LOCAL, "metal"))
    assert "void stash(threadgroup float* tile, uint l, float v)" in metal


def test_aliased_private_pointers_are_refused_by_inout_targets(tmp_path):
    with pytest.raises(
        DirectXPrivatePointerParameterError, match="same backing object"
    ):
        translate(tmp_path, ALIASED, "directx")
    # Metal keeps the pointers, so both parameters still address one variable.
    metal = flat(translate(tmp_path, ALIASED, "metal"))
    assert "split(fin[i], &a, &a);" in metal


def _run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_translation_compiles_as_hlsl(name, tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not on PATH")
    code = translate(tmp_path, SOURCES[name], "directx")
    (tmp_path / "kernel.hlsl").write_text(code, encoding="utf-8")
    entry = re.findall(r"void\s+(\w+)\s*\(", code)[-1]
    _run(
        [
            dxc,
            "-T",
            "cs_6_6",
            "-E",
            entry,
            "-HV",
            "2021",
            "kernel.hlsl",
            "-Fo",
            "k.bin",
        ],
        tmp_path,
    )


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_translation_compiles_as_glsl(name, tmp_path):
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not on PATH")
    (tmp_path / "kernel.comp").write_text(
        translate(tmp_path, SOURCES[name], "opengl"), encoding="utf-8"
    )
    # A kernel without reqd_work_group_size leaves the workgroup size to the host, which Vulkan specializes.
    _run(
        [
            "glslangValidator",
            "-V",
            "--target-env",
            "vulkan1.1",
            "kernel.comp",
            "-o",
            "k.spv",
        ],
        tmp_path,
    )
