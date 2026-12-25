"""A translation that selects one CUDA or HIP kernel checks only what that kernel's artifact contains.

The DirectX, Metal, OpenGL and SPIR-V generators write a selected entry without the program's other kernels and
without the buffers and scalar-parameter blocks the kernel lowering hoists out of those kernels' parameters. The
undeclared-name checks read all of them anyway, so one kernel over a type CrossGL does not define refused every other
kernel of the file: a file that defines ``fill_f32`` next to an unknown ``fill_f8`` (as real kernel libraries do under
``#if __CUDA_ARCH__ >= 800``) could not translate ``fill_f32`` to any target. A whole-file translation, and a
translation of the kernel over the undeclared type, still fail closed.
"""

import shutil
import subprocess

import pytest

import crosstl

SUFFIX = {"cuda": "cu", "hip": "hip"}
TARGETS = ("metal", "directx", "opengl", "vulkan")

SOURCE = r"""
extern "C" __global__ void fill_f32(float *buf, float value, const size_t numel) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
        buf[i] = value;
    }
}

extern "C" __global__ void fill_f8(__nv_fp8_unknown *buf, __nv_fp8_unknown value, const size_t numel) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += blockDim.x * gridDim.x) {
        buf[i] = value;
    }
}
"""


def _translate(tmp_path, language, backend, entry_point=None):
    path = tmp_path / f"kernel.{SUFFIX[language]}"
    path.write_text(SOURCE)
    return crosstl.translate(
        str(path), backend=backend, format_output=False, entry_point=entry_point
    )


@pytest.mark.parametrize("language", sorted(SUFFIX))
@pytest.mark.parametrize("backend", TARGETS)
def test_selected_kernel_skips_other_kernels_types(tmp_path, language, backend):
    code = _translate(tmp_path, language, backend, entry_point="fill_f32")
    assert "fill_f32" in code
    assert "__nv_fp8_unknown" not in code
    assert "fill_f8" not in code


@pytest.mark.parametrize("language", sorted(SUFFIX))
@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("entry_point", [None, "fill_f8"])
def test_undeclared_type_still_refused(tmp_path, language, backend, entry_point):
    with pytest.raises(Exception) as error:
        _translate(tmp_path, language, backend, entry_point=entry_point)
    assert (
        getattr(error.value, "project_diagnostic_code", None)
        == "project.translate.undeclared-type"
    )
    assert "__nv_fp8_unknown" in str(error.value)


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs the Metal compiler")
def test_selected_kernel_compiles_as_metal(tmp_path):
    (tmp_path / "out.metal").write_text(
        _translate(tmp_path, "cuda", "metal", entry_point="fill_f32")
    )
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal", "-o", "out.air"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if "unable to find utility" in result.stderr:
        pytest.skip("the Metal toolchain is not installed")
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.skipif(
    shutil.which("glslangValidator") is None, reason="needs glslangValidator"
)
def test_selected_kernel_compiles_as_glsl(tmp_path):
    (tmp_path / "out.comp").write_text(
        _translate(tmp_path, "cuda", "opengl", entry_point="fill_f32")
    )
    result = subprocess.run(
        ["glslangValidator", "-V", "out.comp", "-o", "out.spv"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
