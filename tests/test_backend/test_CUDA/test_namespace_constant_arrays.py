"""CUDA and HIP input of namespace-scope constant arrays and ``dim3`` constructor declarations.

* ``const float KT[3] = {1.0f, 2.0f, 3.0f};`` imported as a mutable ``var``, so CUDA and HIP output declared a host
  array that device code cannot read (issue #3561). A ``const`` or ``constexpr`` array whose braced initializer is
  constant now imports as a CrossGL ``const`` array.
* ``float a[] = {...}`` imported without its extent (``array<f32>``, a runtime-sized array). The extent is now the
  number of the initializer's elements ([dcl.init.aggr]/6).
* ``const dim3 BLOCK(N, N);`` at namespace scope, with ``N`` a constant, was dropped by CUDA input and written as a
  function by HIP input; ``int width = 64; const dim3 block(width, 4);`` was refused with an untyped syntax error;
  CUDA input wrote ``dim3 b(w)`` and ``dim3(w, 2)`` as ``vec3<u32>(w)`` (a splat) and ``vec3<u32>(w, 2)`` (issue
  #3560). The parentheses name a constructor's arguments when they name variables, and CUDA sets every component
  that is not given to 1.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCES = ("cuda", "hip")
SUFFIX = {"cuda": "cu", "hip": "hip"}

CONSTANT_ARRAYS = """
const float KT[3] = {1.0f, 2.0f, 3.0f};
constexpr int KI[2] = {4, 5};
static const float KS[2] = {0.5f, 0.25f};
const float KU[] = {1.0f, 3.0f};
constexpr float KM[2][2] = {{1.0f, 2.0f}, {3.0f, 4.0f}};
const float KF = 2.0f;
extern "C" __global__ void k(float* values) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float local[] = {1.0f, 2.0f, 3.0f};
    values[i] = values[i] * KT[i % 3] + KI[i % 2] + KS[i % 2] + KU[i % 2] + KM[1][i % 2] + KF
        + local[i % 3];
}
"""

DIM3 = """
constexpr int N = 4;
int width = 64;
const dim3 BLOCK(N, N);
const dim3 GRID(8);
const dim3 wide(width, 4);
extern "C" __global__ void k(float* values) {
    int w = 16;
    const dim3 block(w, 4);
    dim3 one(w);
    dim3 two = dim3(w, 2);
    values[threadIdx.x] = BLOCK.x + BLOCK.z + GRID.y + wide.z + block.z + one.y + two.z;
}
"""


def _import(tmp_path, source, code):
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(code)
    return crosstl.translate(str(path), backend="cgl", format_output=False), path


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            "out.hip",
        ]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("source", SOURCES)
def test_constant_arrays_import_as_crossgl_constants(tmp_path, source):
    crossgl, _ = _import(tmp_path, source, CONSTANT_ARRAYS)
    assert "const array<f32, 3> KT = {1.0f, 2.0f, 3.0f};" in crossgl
    assert "const array<i32, 2> KI = {4, 5};" in crossgl
    assert "const array<f32, 2> KS = {0.5f, 0.25f};" in crossgl
    assert "const array<f32, 2> KU = {1.0f, 3.0f};" in crossgl
    assert "const array<array<f32, 2>, 2> KM = {{1.0f, 2.0f}, {3.0f, 4.0f}};" in crossgl
    assert "var local: array<f32, 3> = {1.0f, 2.0f, 3.0f};" in crossgl
    assert "array<f32> =" not in crossgl
    assert not re.search(r"\bvar K[TISUM]\b", crossgl)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_constant_arrays_are_device_readable(tmp_path, source, target):
    _, path = _import(tmp_path, source, CONSTANT_ARRAYS)
    code = crosstl.translate(str(path), backend=target)
    assert "__device__ const float KT[3] = {1.0f, 2.0f, 3.0f};" in code
    assert "__device__ const float KU[2] = {1.0f, 3.0f};" in code
    _compile(tmp_path, code, target)


@pytest.mark.parametrize("source", SOURCES)
def test_constant_arrays_reach_the_shading_languages(tmp_path, source):
    _, path = _import(tmp_path, source, CONSTANT_ARRAYS)
    hlsl = crosstl.translate(str(path), backend="directx")
    assert "static const float KT[3] = {1.0, 2.0, 3.0};" in hlsl
    metal = crosstl.translate(str(path), backend="metal")
    assert "constant float KT[3] = {1.0, 2.0, 3.0};" in metal
    glsl = crosstl.translate(str(path), backend="opengl")
    assert "const float KT[3] = float[3](1.0, 2.0, 3.0);" in glsl


@pytest.mark.parametrize("source", SOURCES)
def test_dim3_constructor_declarations(tmp_path, source):
    crossgl, _ = _import(tmp_path, source, DIM3)
    assert "const vec3<u32> BLOCK = vec3<u32>(N, N, 1);" in crossgl
    assert "const vec3<u32> GRID = vec3<u32>(8, 1, 1);" in crossgl
    # ``width`` is a variable, so ``wide`` is initialized when the program starts.
    assert "var wide: vec3<u32> = vec3<u32>(width, 4, 1);" in crossgl
    assert "var block: vec3<u32> = vec3<u32>(w, 4, 1);" in crossgl
    assert "var one: vec3<u32> = vec3<u32>(w, 1, 1);" in crossgl
    assert "var two: vec3<u32> = vec3<u32>(w, 2, 1);" in crossgl
    assert "fn BLOCK" not in crossgl and " BLOCK(" not in crossgl


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_dim3_constants_fold_for_device_code(tmp_path, source, target):
    _, path = _import(tmp_path, source, DIM3)
    code = crosstl.translate(str(path), backend=target)
    assert "__device__ const uint3 BLOCK = {4u, 4u, 1u};" in code
    assert "__device__ const uint3 GRID = {8u, 1u, 1u};" in code
    _compile(tmp_path, code, target)


@pytest.mark.parametrize("source", SOURCES)
def test_a_parameter_list_of_types_stays_a_function_declaration(tmp_path, source):
    code = """
constexpr int N = 4;
__device__ float scale(float, int);
__device__ float scale(float x, int n) { return x * n; }
extern "C" __global__ void k(float* values) { values[threadIdx.x] = scale(values[threadIdx.x], N); }
"""
    crossgl, _ = _import(tmp_path, source, code)
    assert re.search(r"f32 scale\(f32 x, i32 n\)", crossgl)
