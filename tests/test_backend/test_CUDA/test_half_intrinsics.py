"""CUDA and HIP input of the ``cuda_fp16.h`` / ``hip_fp16.h`` half and bfloat16 intrinsics.

The importers kept ``__hmul(a, b)``, ``hsqrt(x)`` and the other half intrinsics as calls, which only CUDA and HIP
declare: HLSL output called an undeclared ``__hmul``, WGSL an undeclared ``hmul_``, and GLSL and SPIR-V refused the
program. They are now the CrossGL operators and built-ins that compute the same value.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCES = ("cuda", "hip")
SUFFIX = {"cuda": "cu", "hip": "hip"}
HEADER = {"cuda": "#include <cuda_fp16.h>\n", "hip": "#include <hip/hip_fp16.h>\n"}

KERNEL = """
extern "C" __global__ void half_ops(const __half* a, const __half* b, __half* out, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = 64;
    __half x = a[i];
    __half y = b[i];
    __half r = __hadd(x, y);
    r = __hfma(__hsub(r, y), __hmul(x, y), __hdiv(x, y));
    r = __hadd(r, __hneg(__habs(x)));
    r = __hadd(r, __hmax(x, y));
    r = __hadd(r, __hmin_nan(x, y));
    r = __hadd(r, __hmul(hsqrt(__habs(x)), hrcp(y)));
    r = __hadd(r, hexp2(hfloor(x)));
    r = __hadd(r, hrint(y));
    out[i] = r;
    flags[i] = (__heq(x, y) ? 1 : 0) | (__hne(x, y) ? 2 : 0) | (__hltu(x, y) ? 4 : 0)
             | (__hisnan(x) ? 8 : 0) | (__hisinf(y) << 4) | (__hadd(i, n) << 8);
}
"""

EXPECTED_CROSSGL = (
    "var r: f16 = (x + y);",
    "r = fma((r - y), (x * y), (x / y));",
    "r = (r + (-abs(x)));",
    "r = (r + fmax(x, y));",
    "r = (r + ((isnan(x) || isnan(y)) ? (x + y) : fmin(x, y)));",
    "r = (r + (sqrt(abs(x)) * (f16(1.0) / y)));",
    "r = (r + exp2(floor(x)));",
    "r = (r + roundEven(y));",
    "((x == y) ? 1 : 0)",
    "(((x < y) || (x > y)) ? 2 : 0)",
    "((!(x >= y)) ? 4 : 0)",
    "(isnan(x) ? 8 : 0)",
    "((isinf(y) ? ((y < f16(0)) ? -1 : 1) : 0) << 4)",
    # __hadd of two ints stays the integer halving add.
    "(((i & n) + ((i ^ n) >> 1)) << 8)",
)


def _write(tmp_path, source, code):
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(HEADER[source] + code)
    return str(path)


def _run(command, cwd):
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def _validate(tmp_path, code, backend):
    """Check ``code`` with the target's own compiler or validator when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        _run(
            [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"],
            tmp_path,
        )
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [shutil.which("hipcc"), "-std=c++17", "--offload-arch=gfx1100"]
        _run([*command, "-c", "out.hip"], tmp_path)
    elif backend == "metal" and shutil.which("xcrun"):
        (tmp_path / "out.metal").write_text(code)
        _run(["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal"], tmp_path)
    elif backend == "opengl" and shutil.which("glslangValidator"):
        (tmp_path / "out.comp").write_text(code)
        _run(["glslangValidator", "-S", "comp", "out.comp"], tmp_path)
    elif backend == "vulkan" and shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "out.spvasm").write_text(code)
        _run(
            ["spirv-as", "--target-env", "vulkan1.0", "out.spvasm", "-o", "out.spv"],
            tmp_path,
        )
        _run(["spirv-val", "--target-env", "vulkan1.0", "out.spv"], tmp_path)
    elif backend == "directx" and shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(code)
        entry = re.search(r"\[numthreads[^\]]*\]\s*void\s+(\w+)", code).group(1)
        command = ["dxc", "-T", "cs_6_2", "-enable-16bit-types", "-E", entry]
        _run([*command, "out.hlsl"], tmp_path)
    elif backend == "wgsl" and shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code)
        _run(["naga", "out.wgsl"], tmp_path)


@pytest.mark.parametrize("source", SOURCES)
def test_half_intrinsics_import_as_crossgl_operations(tmp_path, source):
    crossgl = crosstl.translate(
        _write(tmp_path, source, KERNEL), backend="cgl", format_output=False
    )

    for expected in EXPECTED_CROSSGL:
        assert expected in crossgl, expected
    assert "__h" not in crossgl.replace("__half", "")
    assert "hsqrt" not in crossgl and "hrcp" not in crossgl


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    "backend", ["metal", "directx", "opengl", "vulkan", "wgsl", "cuda", "hip"]
)
def test_half_intrinsics_reach_every_target(tmp_path, source, backend):
    output = crosstl.translate(
        _write(tmp_path, source, KERNEL), backend=backend, format_output=False
    )

    assert "__hmul" not in output and "hmul_" not in output
    _validate(tmp_path, output, backend)


@pytest.mark.parametrize("source", SOURCES)
def test_bfloat16_intrinsics_share_the_half_forms(tmp_path, source):
    header = (
        "#include <cuda_bf16.h>\n"
        if source == "cuda"
        else "#include <hip/hip_bf16.h>\n#define __nv_bfloat16 __hip_bfloat16\n"
    )
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(header + """
        extern "C" __global__ void k(__nv_bfloat16* v) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            __nv_bfloat16 x = v[i];
            v[i] = __hadd(__hmul(x, x), hrcp(x));
        }
    """)
    crossgl = crosstl.translate(str(path), backend="cgl", format_output=False)

    assert "v[i] = ((x * x) + (bfloat16(1.0) / x));" in crossgl


@pytest.mark.parametrize("source", SOURCES)
def test_round_to_nearest_forms_forbid_contraction(tmp_path, source):
    crossgl = crosstl.translate(
        _write(
            tmp_path,
            source,
            """
            extern "C" __global__ void k(__half* v) {
                unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
                v[i] = __hadd_rn(__hmul_rn(v[i], v[i]), v[i]);
            }
        """,
        ),
        backend="cgl",
        format_output=False,
    )

    assert "@precise" in crossgl
    assert "v[i] = ((v[i] * v[i]) + v[i]);" in crossgl


@pytest.mark.parametrize("source", SOURCES)
def test_a_form_that_reads_an_operand_twice_refuses_side_effects(tmp_path, source):
    path = _write(
        tmp_path,
        source,
        """
        __device__ __half next(__half* p) { return *p; }
        extern "C" __global__ void k(__half* v, int* flags) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            flags[i] = __hne(next(v), v[i]) ? 1 : 0;
        }
    """,
    )

    with pytest.raises(Exception, match="reads its operand"):
        crosstl.translate(path, backend="cgl", format_output=False)


@pytest.mark.parametrize("source", SOURCES)
def test_a_program_function_named_like_an_unreserved_intrinsic_is_called(
    tmp_path, source
):
    crossgl = crosstl.translate(
        _write(
            tmp_path,
            source,
            """
            __device__ float hsqrt(float x) { return x * 0.5f; }
            extern "C" __global__ void k(float* v) {
                unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
                v[i] = hsqrt(v[i]);
            }
        """,
        ),
        backend="cgl",
        format_output=False,
    )

    assert "v[i] = hsqrt(v[i]);" in crossgl
