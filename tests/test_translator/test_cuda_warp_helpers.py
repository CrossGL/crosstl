"""CUDA device functions that use warp intrinsics are expanded into the kernels that call them.

The warp emulation works only inside a compute entry point, and every such function used to be refused
(``helper-function``), although real kernels keep their warp reductions in device functions: candle's ``softmax``,
``rmsnorm`` and ``layernorm`` call ``warp_reduce_sum``. Each call is now replaced by the function's body, so the
emulation sees the intrinsic in the kernel under every condition that leads to it, and the expanded functions are
dropped. The forms the expansion cannot express keep a typed refusal. (HIP imports its warp intrinsics as wave
operations over the hardware wavefront, which helpers already pass on, so HIP sources are not expanded.)
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError
from crosstl.translator.semantics.warp import CudaWarpIntrinsicUnsupportedError
from tests.kernel_value_helpers import kernel_values

TARGETS = ("metal", "directx", "opengl", "vulkan")
SUFFIX = {"cuda": "cu", "hip": "hip"}

WARP_REDUCE = r"""
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}
"""

ROW_SUM = WARP_REDUCE + r"""
extern "C" __global__ void row_sum(const float *x, float *dst, const int ncols) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += 32) {
        tmp += x[row * ncols + col];
    }
    tmp = warp_reduce_sum(tmp);
    if (tid == 0) {
        dst[row] = tmp;
    }
}
"""

# A generic block-wide reduction over a pointer parameter, which calls the warp reduction twice through a nested
# generic helper; the kernel instantiates it explicitly, as candle's softmax kernels do.
GENERIC_SOFTMAX = r"""
template <typename T>
__device__ __forceinline__ T warp_max(T x) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, mask, 32));
    }
    return x;
}

template <typename T, typename ACC>
__device__ void softmax(const T *x, T *dst, const int ncols) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    T max_val = -INFINITY;
    for (int col = tid; col < ncols; col += 32) {
        max_val = fmaxf(max_val, x[row * ncols + col]);
    }
    max_val = warp_max<T>(max_val);
    ACC tmp = 0.;
    for (int col = tid; col < ncols; col += 32) {
        const T val = expf(x[row * ncols + col] - max_val);
        tmp += static_cast<ACC>(val);
        dst[row * ncols + col] = val;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 32);
    }
    const ACC inv_tmp = 1. / tmp;
    for (int col = tid; col < ncols; col += 32) {
        dst[row * ncols + col] *= inv_tmp;
    }
}

extern "C" __global__ void softmax_f32(const float *src, float *dst, const int n_cols) {
    softmax<float, float>(src, dst, n_cols);
}
"""


def _translate(tmp_path, code, backend, language="cuda", size=32, entry_point=None):
    path = tmp_path / f"kernel.{SUFFIX[language]}"
    path.write_text(code)
    return crosstl.translate(
        str(path),
        backend=backend,
        format_output=False,
        source_options={"threadgroup_size": [size, 1, 1]},
        entry_point=entry_point,
    )


def _refusal(tmp_path, code, backend="metal", size=32):
    with pytest.raises(CudaWarpIntrinsicUnsupportedError) as raised:
        _translate(tmp_path, code, backend, size=size)
    assert raised.value.code == (
        f"project.translate.{backend}-cuda-warp-intrinsic-unsupported"
    )
    return raised.value.reason_code


def _run(command, cwd):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=300)


def _validate(tmp_path, code, backend):
    """Compile ``code`` with the target's reference tool when it is installed."""
    if backend == "metal" and shutil.which("xcrun"):
        (tmp_path / "out.metal").write_text(code)
        result = _run(
            ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal", "-o", "out.air"],
            tmp_path,
        )
        if "unable to find utility" not in result.stderr:
            assert result.returncode == 0, result.stderr[-2000:]
    elif backend == "opengl" and shutil.which("glslangValidator"):
        (tmp_path / "out.comp").write_text(code)
        result = _run(
            [
                "glslangValidator",
                "-V",
                "--target-env",
                "vulkan1.1",
                "out.comp",
                "-o",
                "out.spv",
            ],
            tmp_path,
        )
        assert result.returncode == 0, result.stdout[-2000:]
    elif backend == "vulkan" and shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "out.spvasm").write_text(code)
        assembled = _run(
            ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
            tmp_path,
        )
        assert assembled.returncode == 0, assembled.stderr[-2000:]
        result = _run(["spirv-val", "--target-env", "vulkan1.1", "out.spv"], tmp_path)
        assert result.returncode == 0, result.stderr[-2000:]
    elif backend == "directx" and shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(code)
        entry = re.search(r"\[numthreads\([^)]*\)\]\s*void\s+(\w+)", code).group(1)
        result = _run(
            ["dxc", "-T", "cs_6_0", "-E", entry, "out.hlsl", "-Fo", "out.dxil"],
            tmp_path,
        )
        assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("backend", TARGETS)
def test_warp_reduction_helper_is_expanded(tmp_path, backend):
    code = _translate(tmp_path, ROW_SUM, backend)
    assert "__shfl" not in code
    assert not re.search(r"\bwarp_reduce_sum\s*\(", code)
    _validate(tmp_path, code, backend)


@pytest.mark.parametrize("backend", TARGETS)
def test_hip_warp_helper_still_translates(tmp_path, backend):
    _validate(tmp_path, _translate(tmp_path, ROW_SUM, backend, "hip"), backend)


@pytest.mark.parametrize("backend", TARGETS)
def test_generic_helpers_are_expanded_with_their_type_arguments(tmp_path, backend):
    code = _translate(tmp_path, GENERIC_SOFTMAX, backend, entry_point="softmax_f32")
    assert "__shfl" not in code
    assert not re.search(r"\b(softmax|warp_max)\s*[<(]", code)
    _validate(tmp_path, code, backend)


def test_expansion_keeps_parameters_by_value(tmp_path):
    """The helper's parameter is a copy: the caller's variable keeps its value until the result is assigned."""
    code = _translate(
        tmp_path,
        WARP_REDUCE + r"""
extern "C" __global__ void twice(float *data) {
    float v = data[threadIdx.x];
    float total = warp_reduce_sum(v);
    data[threadIdx.x] = total + v;
}
""",
        "metal",
    )
    body = code[code.index("kernel void") :]
    assert re.search(r"float x_\d+ = v;", body)
    assert re.search(r"data\[[^]]+\] = total \+ v;", body)


def test_whole_file_translation_drops_the_expanded_helper(tmp_path):
    code = _translate(tmp_path, ROW_SUM, "metal")
    assert not re.search(r"\bwarp_reduce_sum\s*\(", code)


def test_multi_warp_workgroup_needs_an_even_number_of_calls(tmp_path):
    divergent = WARP_REDUCE + r"""
extern "C" __global__ void k(float *data) {
    float v = data[threadIdx.x];
    while (v < 16) {
        v = warp_reduce_sum(v);
    }
    data[threadIdx.x] = v;
}
"""
    assert _refusal(tmp_path, divergent, size=64) == "non-uniform-control-flow"
    uniform = divergent.replace("while (v < 16) {", "if (blockIdx.x < 16) {")
    assert "__shfl" not in _translate(tmp_path, uniform, "metal", size=64)


@pytest.mark.parametrize(
    "helper, call, reason",
    [
        (
            "__device__ float f(float x) { for (int i = 1; i < 4; i++) { "
            "x = __shfl_xor_sync(0xffffffff, x, i, 32); if (i > 2) return x; } return 0; }",
            "v = f(v);",
            "helper-early-return",
        ),
        (
            "__device__ float f(float x, int n) { "
            "float y = __shfl_xor_sync(0xffffffff, x, 1, 32); return f(y, n - 1); }",
            "v = f(v, 2);",
            "helper-recursion",
        ),
        (
            "__device__ float f(float x) { return __shfl_xor_sync(0xffffffff, x, 1, 32); }",
            "v = v > 0.0f ? f(v) : v;",
            "helper-conditional-evaluation",
        ),
    ],
)
def test_unexpandable_helpers_are_refused(tmp_path, helper, call, reason):
    code = helper + r"""
extern "C" __global__ void k(float *data) {
    float v = data[threadIdx.x];
    CALL
    data[threadIdx.x] = v;
}
""".replace("CALL", call)
    assert _refusal(tmp_path, code) == reason


def test_selected_kernel_ignores_helpers_of_other_kernels(tmp_path):
    """A kernel that is not translated keeps its helper call; only the selected kernel's calls are expanded."""
    code = ROW_SUM + r"""
extern "C" __global__ void other(float *data) {
    float v = data[threadIdx.x];
    while (v < 3) {
        v = warp_reduce_sum(v);
    }
    data[threadIdx.x] = v;
}
"""
    translated = _translate(tmp_path, code, "metal", size=64, entry_point="row_sum")
    assert "__shfl" not in translated
    with pytest.raises(CudaWarpIntrinsicUnsupportedError):
        _translate(tmp_path, code, "metal", size=64, entry_point="other")


TWO_ENTRIES = """
shader S {
    buffer float* data @binding(0);
    compute plain {
        layout(local_size_x = 32) in;
        void main() { data[gl_GlobalInvocationID.x] += 1.0; }
    }
    compute reduce {
        layout(local_size_x = 32) in;
        void main() {
            float v = data[gl_GlobalInvocationID.x];
            %s
            data[gl_GlobalInvocationID.x] = v;
        }
    }
}
"""


@pytest.mark.parametrize("backend", ["opengl", "directx", "metal", "vulkan"])
def test_translate_entries_expands_the_warp_intrinsics_of_every_entry_it_writes(
    tmp_path, backend
):
    path = tmp_path / "two.cgl"
    path.write_text(
        TWO_ENTRIES % "v += __shfl_down_sync(0xFFFFFFFF, v, 16);", encoding="utf-8"
    )
    artifacts = crosstl.translate_entries(
        str(path), backend, ["plain", "reduce"], format_output=False
    )
    assert "__shfl" not in artifacts["reduce"]
    for name, code in artifacts.items():
        assert code == crosstl.translate(
            str(path), backend=backend, format_output=False, entry_point=name
        )


def test_translate_entries_refuses_an_undeclared_call_in_any_entry_it_writes(tmp_path):
    path = tmp_path / "two.cgl"
    path.write_text(TWO_ENTRIES % "v = missing(v);", encoding="utf-8")
    with pytest.raises(UndeclaredFunctionError, match="missing"):
        crosstl.translate_entries(str(path), "opengl", ["plain", "reduce"])
    assert crosstl.translate_entries(str(path), "opengl", ["plain"])


def test_an_early_return_is_refused_only_where_a_translated_entry_reaches_it(tmp_path):
    source = """
__device__ float f(float x) { for (;;) { x = __shfl_xor_sync(0xffffffff, x, 1, 32); return x; } }
__device__ float g(float x) { return f(x) + 1.0f; }
extern "C" __global__ void a(float *data) { data[threadIdx.x] = g(data[threadIdx.x]); }
extern "C" __global__ void b(float *data) {
    data[threadIdx.x] = __shfl_xor_sync(0xffffffff, data[threadIdx.x], 1, 32);
}
"""
    assert _refusal(tmp_path, source) == "helper-early-return"
    assert "threadgroup_barrier" in _translate(
        tmp_path, source, "metal", entry_point="b"
    )


EARLY_RETURNS = """
template <typename T> static __device__ T total(T x, int n) {
    if (n > 100) return x;
    if (n > 50) { x += 1; } else if (n > 40) { return x * 2; }
    for (int m = 16; m > 0; m >>= 1) x += __shfl_xor_sync(0xffffffff, x, m, 32);
    return x;
}
static __device__ void row(float *o, int r, int rows, float v) {
    if (r >= rows) { return; }
    const int t = threadIdx.x;
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m, 32);
    if (t == 0) { o[r] = v; }
}
__global__ void k(float *o) {
    float v = threadIdx.x + 1;
    row(o, blockIdx.x, 2, v);
    row(o, 7, 2, v);
    float a = total(v, 60);
    float b = total(v, 45);
    float c = total(v, 101);
    if (threadIdx.x == 3) { o[2] = a; o[3] = b; o[4] = c; }
}
"""


@pytest.mark.parametrize("target", ("opengl", "directx", "vulkan", "wgsl"))
def test_a_helper_that_returns_early_has_the_values_of_cuda(tmp_path, target):
    # The lanes hold 1 to 32: their sum, the sum of one more each, and what lane 3 has when it returns early.
    written = kernel_values(
        tmp_path,
        EARLY_RETURNS,
        target,
        [("f", [0.0] * 5)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [32, 1, 1]},
    )
    assert list(written[0]) == [528.0, 0.0, 560.0, 8.0, 4.0]


def test_warp_names_skip_reserved_suffixes_without_rescanning_the_earlier_ones():
    from crosstl.translator import parse
    from crosstl.translator.semantics.warp_helpers import HelperInliner

    class Names(set):
        probes = 0

        def __contains__(self, item):
            self.probes += 1
            return super().__contains__(item)

    names = Names({"lane_0", "lane_2"})
    shader = parse("shader Empty { compute { void main() {} } }")
    inliner = HelperInliner(shader, None, None, names)
    assert inliner.fresh("lane") == "lane_1"
    assert inliner.fresh("other") == "other_0"
    # An intervening declaration takes a name beyond the first gap.
    names.add("lane_4")
    assert inliner.fresh("lane") == "lane_3"
    for index in range(5, 205):
        assert inliner.fresh("lane") == f"lane_{index}"
    assert names.probes <= len(names) * 2


def test_final_barrier_check_does_not_collect_variable_names(monkeypatch):
    from crosstl.translator import parse
    from crosstl.translator.semantics.warp_barrier_checks import check_warp_barriers

    program = parse("shader Empty { compute { void main() {} } }")
    walks = []
    walk = program.walk

    def counted():
        walks.append(None)
        return walk()

    monkeypatch.setattr(program, "walk", counted)
    check_warp_barriers(program, "opengl")
    assert len(walks) == 1  # One check for a marked barrier.


RESERVED = WARP_REDUCE + """
extern "C" __global__ void reduce_pair(const float *src, float *dst) {
    float x_0 = src[threadIdx.x];
    float x_2 = src[threadIdx.x + 32];
    float cgl_warp_value_0 = warp_reduce_sum(x_0);
    float cgl_warp_value_2 = warp_reduce_sum(x_2);
    dst[threadIdx.x] = cgl_warp_value_0 + cgl_warp_value_2;
}
"""


def test_multiple_expansions_preserve_user_names_and_use_the_first_free_suffix(
    tmp_path,
):
    code = _translate(tmp_path, RESERVED, "opengl")
    for index, source in [(1, 0), (3, 2)]:
        assert f"float x_{index} = x_{source};" in code
        assert f"float cgl_warp_value_{index} = x_{index};" in code


@pytest.mark.parametrize("target", ("opengl", "directx", "vulkan", "wgsl"))
def test_each_warp_expansion_reads_its_own_input(tmp_path, target):
    source = [float(n) for n in range(64)]
    _, written = kernel_values(
        tmp_path,
        RESERVED,
        target,
        [("f", source), ("f", [0.0] * 32)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [32, 1, 1]},
    )
    assert list(written) == [sum(source)] * 32
