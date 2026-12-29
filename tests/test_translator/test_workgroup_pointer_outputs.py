"""CUDA device functions returning addresses of their shared arrays through T**."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import (
    DirectXPrivatePointerParameterError,
)
from crosstl.translator.codegen.opengl_values import OpenGLPrivatePointerParameterError
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from tests.kernel_value_helpers import run_code


def _translate(tmp_path, source, target):
    path = tmp_path / "tiles.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _assembly(tmp_path, source, target, *, lanes=1):
    code = _translate(tmp_path, source, target)
    if target == "vulkan":
        return code
    if target == "directx":
        if not all(map(shutil.which, ("dxc", "spirv-dis"))):
            pytest.skip("needs DXC and SPIRV-Tools")
        shader, binary = tmp_path / "tile.hlsl", tmp_path / "tile.spv"
        shader.write_text(code)
        subprocess.run(
            [
                "dxc",
                "-spirv",
                "-fspv-target-env=vulkan1.1",
                "-WX",
                "-T",
                "cs_6_0",
                "-E",
                "CSMain",
                f"-DCROSSGL_WORKGROUP_SIZE_X={lanes}",
                "-DCROSSGL_WORKGROUP_SIZE_Y=1",
                "-DCROSSGL_WORKGROUP_SIZE_Z=1",
                shader,
                "-Fo",
                binary,
            ],
            check=True,
        )
        return subprocess.check_output(["spirv-dis", binary], text=True)
    from tools.coverage import execution, validators

    if not validators.available("glsl"):
        pytest.skip("needs glslang")
    diagnostics = []
    assembly = execution.as_spirv("glsl", code, diagnostics=diagnostics)
    assert assembly, diagnostics
    return assembly


REPEATED = """
__device__ void first(int** out) {
    __shared__ int tile[4];
    *out = tile;
}
__device__ void second(int** out) {
    __shared__ int tile[4];
    *out = tile;
}
extern "C" __global__ void run(const int* src, int* dst) {
    int tile_1 = src[2];
    int* a = nullptr;
    int* b = nullptr;
    int* c = nullptr;
    first(&a);
    second(&b);
    a[1] = src[0];
    b[1] = src[1];
    first(&c);
    c[2] = tile_1;
    dst[0] = c[1];
    dst[1] = b[1];
    dst[2] = a[2];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_shared_array_is_per_declaration_not_per_call(tmp_path, target):
    code = _assembly(tmp_path, REPEATED, target)
    assert len(re.findall(r"OpVariable %\S+ Workgroup\b", code)) == 2
    _, dst = run_code(tmp_path, None, code, [("i", [11, 13, 17]), ("i", [0] * 3)], 1)
    assert dst == [11, 13, 17]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_caller_and_callee_share_arrays_with_different_views(tmp_path, target):
    source = """
__device__ void allocate(int** words, int** spare) {
    (void)spare;
    __shared__ float tile[4];
    *words = (int*)tile;
}
__device__ int combine(int* a, int* b) { return a[0] + b[1]; }
__device__ int load(int x, int y) {
    int* words = nullptr;
    int* spare = nullptr;
    allocate(&words, &spare);
    __shared__ int tile[4];
    words[0] = x;
    tile[1] = y;
    return combine(words, tile);
}
extern "C" __global__ void run(const int* src, int* dst) { dst[0] = load(src[0], src[1]); }
"""
    code = _assembly(tmp_path, source, target)
    _, dst = run_code(tmp_path, None, code, [("i", [19, 23]), ("i", [0])], 1)
    assert dst == [42]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_a_lane_can_read_another_lanes_write_through_a_second_call(tmp_path, target):
    source = """
__device__ void share(int **out) {
    __shared__ int tile[4];
    *out = tile;
}
extern "C" __global__ void run(const int* src, int* dst) {
    int* writer = nullptr;
    int* reader = nullptr;
    share(&writer);
    share(&reader);
    unsigned lane = threadIdx.x;
    writer[lane] = src[lane];
    __syncthreads();
    dst[lane] = reader[(lane + 1u) % blockDim.x];
}
"""
    code = _assembly(tmp_path, source, target, lanes=4)
    assert len(re.findall(r"OpVariable %\S+ Workgroup\b", code)) == 1
    assembly = code if target == "directx" else _four_lanes(tmp_path, code)
    _, dst = run_code(
        tmp_path, None, assembly, [("i", [11, 13, 19, 23]), ("i", [-1] * 5)], 1
    )
    assert dst == [13, 19, 23, 11, -1]


def _four_lanes(tmp_path, code):
    # CUDA leaves the launch size to the caller. Specialize the x dimension to four
    # lanes to distinguish one array per workgroup from copies private to each lane.
    if not all(map(shutil.which, ("spirv-as", "spirv-opt", "spirv-dis"))):
        pytest.skip("needs SPIRV-Tools")
    binary, sized = tmp_path / "kernel.spv", tmp_path / "sized.spv"
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", "-o", binary],
        input=code,
        text=True,
        check=True,
    )
    subprocess.run(
        ["spirv-opt", "--set-spec-const-default-value", "0:4", binary, "-o", sized],
        check=True,
    )
    return subprocess.check_output(["spirv-dis", sized], text=True)


@pytest.mark.parametrize(
    "source",
    [
        REPEATED.replace("*out = tile;", "*out = tile; tile[1] = 7;", 1),
        REPEATED.replace("first(&c);", "if (src[1]) { first(&c); }"),
        REPEATED.replace("first(int** out)", "first(int** out, int** unused)")
        .replace("first(&a);", "int i = 0; int* extra[2]; first(&a, &extra[i++]);")
        .replace("first(&c);", "first(&c, &extra[1]);")
        .replace("dst[2] = a[2];", "dst[2] = a[2] + i;"),
    ],
    ids=["other-side-effect", "conditional-call", "unused-argument-effect"],
)
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_partial_lowering_cannot_drop_a_call_or_an_effect(tmp_path, source, target):
    if target == "opengl":
        error, reason = (
            OpenGLPrivatePointerParameterError,
            "no concrete fixed backing array",
        )
    elif target == "directx":
        error, reason = (
            DirectXPrivatePointerParameterError,
            "unlowered private pointer local|no provable bounded span",
        )
    else:
        error, reason = SpirvLoweringRefused, "points to a generic pointer"
    with pytest.raises(error, match=reason):
        _translate(tmp_path, source, target)
