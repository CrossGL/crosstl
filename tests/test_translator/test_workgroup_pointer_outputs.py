"""CUDA device functions returning addresses of their shared arrays through T**."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import (
    DirectXPrivatePointerParameterError,
)
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused
from crosstl.translator.codegen.opengl_values import OpenGLPrivatePointerParameterError
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from tests.kernel_value_helpers import kernel_values, run_code
from tests.metal_compiler import compile_where_available
from tests.metal_compute_dispatch import dispatch_word_buffer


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


ALIASED = """
__device__ void allocate(int **a, int **b) {
    __shared__ int left[4];
    __shared__ int right[4];
    *a = left;
    *b = right;
}
extern "C" __global__ void run(int* data) {
    int *a = nullptr;
    int *b = nullptr;
    int *last = nullptr;
    allocate(&a, &b);
    allocate(&last, &last);
    a[0] = data[0];
    b[0] = data[1];
    last[0] += data[2];
    data[3] = a[0];
    data[4] = b[0];
}
"""


def test_metal_reuses_each_shared_array_and_keeps_the_output_order(tmp_path):
    code = _translate(tmp_path, ALIASED, "metal")
    left, right = re.findall(r"threadgroup int (\w+)\[4\];", code)
    assert "allocate(" not in code
    assert f"a = {left};" in code and f"b = {right};" in code
    assert re.findall(r"\blast = (?!nullptr)(\w+);", code) == [left, right]
    compile_where_available(tmp_path, code)


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "metal"])
def test_the_last_store_wins_for_aliased_shared_pointer_outputs(tmp_path, target):
    words = [17, 23, -9, 0, 0, 42]
    if target == "metal":
        code = _translate(tmp_path, ALIASED, target)
        got = dispatch_word_buffer(
            code, tmp_path, words, "CROSSTL_REQUIRE_REFERENCE_ALIASING_EXECUTION"
        )
    else:
        code = _assembly(tmp_path, ALIASED, target)
        [got] = run_code(tmp_path, None, code, [("i", words)], 1)
    assert got == [17, 23, -9, 17, 14, 42]


def test_metal_gives_each_kernel_only_its_own_shared_arrays(tmp_path):
    source = """
__device__ void first(int** out) { __shared__ int tile[4]; *out = tile; }
__device__ void second(int** out) { __shared__ int tile[8]; *out = tile; }
extern "C" __global__ void small(int* data) {
    int *a = nullptr;
    first(&a);
    a[threadIdx.x] = data[threadIdx.x];
    __syncthreads();
    data[threadIdx.x] = a[threadIdx.x ^ 1u];
}
extern "C" __global__ void large(int* data) {
    int *a = nullptr;
    second(&a);
    a[threadIdx.x] = data[threadIdx.x];
    __syncthreads();
    data[threadIdx.x] = a[threadIdx.x ^ 1u];
}
"""
    code = _translate(tmp_path, source, "metal")
    kernels = dict(re.findall(r"kernel void kernel_(\w+)\([^{}]+\) \{([^{}]*)\}", code))
    for name, size in [("small", "4"), ("large", "8")]:
        body = kernels[name]
        assert re.findall(r"threadgroup int \w+\[(\d+)\];", body) == [size]
        assert body.index("a[") < body.index("threadgroup_barrier(") < body.rindex("a[")
    compile_where_available(tmp_path, code)


@pytest.mark.parametrize(
    "source, buffers, expected",
    [
        (
            ALIASED.replace("*b = right;", "*b = right; (*a)[0] = 4;"),
            [[3, 5, 11, 0, 0]],
            [3, 5, 11, 3, 16],
        ),
        (
            REPEATED.replace("*out = tile;", "*out = tile; tile[1] = 7;", 1),
            [[3, 5, 11], [0, 0, 0]],
            [7, 5, 11],
        ),
        (
            REPEATED.replace("first(&c);", "if (src[1]) { first(&c); }"),
            [[3, 5, 11], [0, 0, 0]],
            [3, 5, 11],
        ),
    ],
    ids=["aliased-output", "other-side-effect", "conditional-call"],
)
def test_metal_writes_out_calls_with_other_effects(tmp_path, source, buffers, expected):
    # Metal output is read back, because no Metal device runs here.
    code = _translate(tmp_path, source, "metal")
    compile_where_available(tmp_path, code)
    words = [("i", words) for words in buffers]
    options = {"threadgroup_size": [1, 1, 1]}
    result = kernel_values(tmp_path, code, "vulkan", words, 1, source_options=options)
    assert result[-1] == expected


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


def test_metal_refuses_pointers_to_unknown_memory(tmp_path):
    source = (
        REPEATED.replace("first(int** out)", "first(int** out, int** unused)")
        .replace("first(&a);", "int i = 0; int* extra[2]; first(&a, &extra[i++]);")
        .replace("first(&c);", "first(&c, &extra[1]);")
    )
    with pytest.raises(MetalLoweringRefused, match="'run.extra' points into"):
        _translate(tmp_path, source, "metal")
