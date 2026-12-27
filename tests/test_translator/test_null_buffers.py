"""A kernel that asks whether the host passed a null pointer for a buffer reads the answer from a constant."""

import re
import shutil

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

# As in candle: ``info`` is null when the values are in order, ``inp`` when the kernel works in place.
KERNEL = """extern "C" __global__ void scale(const unsigned *info, const float *inp, float *out) {
    unsigned i = threadIdx.x + blockDim.x * blockIdx.x;
    unsigned from = info == nullptr ? i : info[i];
    float x = inp ? inp[from] : out[i];
    if (nullptr != info && !(inp == NULL)) { x += 0.5f; }
    if (!inp) { x = -x; }
    out[i] = 2.0f * x;
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
kernel void scale(device const uint *info [[buffer(0)]], device const float *inp [[buffer(1)]],
                  device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint from = info == nullptr ? i : info[i];
    float x = inp ? inp[from] : out[i];
    if (nullptr != info && !(inp == nullptr)) { x += 0.5f; }
    if (!inp) { x = -x; }
    out[i] = 2.0f * x;
}
"""
BUFFERS = [("I", [2, 1, 0]), ("f", [1.0, 2.0, 3.0]), ("f", [10.0, 20.0, 30.0])]


def _specialised(target, code, values):
    """``code``, as SPIR-V assembly or for HLSL and WGSL as text, with ``values`` of its constants."""
    from tools.coverage import execution, validators

    if target == "directx":
        defines = (
            f"#define CROSSGL_SPECIALIZE_{n} {int(v)}\n" for n, v in values.items()
        )
        return "hlsl", "".join(defines) + code
    if target == "wgsl":
        for name, value in values.items():
            declared = rf"@id\(\d+\)\s*override {name}: bool;"
            code, count = re.subn(
                declared, f"const {name} = {str(value).lower()};", code
            )
            assert count == 1
        return "wgsl", code
    language = VALUE_TARGETS[target]
    if language:
        if not validators.available(language) or not shutil.which("spirv-as"):
            pytest.skip(f"needs the {language} compiler and spirv-as")
        code = execution.as_spirv(language, code)
    ids = re.findall(r"OpDecorate (%\w+) SpecId (\d+)", code)
    assert len(ids) == len(values)
    for (name, _), value in zip(sorted(ids, key=lambda i: int(i[1])), values.values()):
        if value:
            code, count = re.subn(
                rf"({name} = )(?:OpSpecConstantFalse( %\w+)|OpSpecConstant( %\w+) 0\b)",
                lambda m: (
                    f"{m[1]}OpSpecConstantTrue{m[2]}"
                    if m[2]
                    else f"{m[1]}OpSpecConstant{m[3]} 1"
                ),
                code,
            )
            assert count == 1
    return None, code


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("source, suffix", [(KERNEL, ".cu"), (METAL, ".metal")])
@pytest.mark.parametrize(
    "info, inp, expected",
    [
        (False, False, [7.0, 5.0, 3.0]),
        (True, False, [2.0, 4.0, 6.0]),
        (True, True, [-20.0, -40.0, -60.0]),
    ],
)
def test_the_host_says_whether_a_buffer_is_null(
    tmp_path, target, source, suffix, info, inp, expected
):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    values = {"scale_info_is_null": info, "scale_inp_is_null": inp}
    language, code = _specialised(target, code, values)
    *_read, written = run_code(tmp_path, language, code, BUFFERS, 3)
    assert written == expected


@pytest.mark.parametrize("target", ("metal", "cuda", "hip"))
def test_targets_with_null_buffers_ask_themselves(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "is_null" not in code
    assert re.search(r"info == nullptr", code), code


def test_each_kernel_has_constants_of_its_own(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(KERNEL + KERNEL.replace("void scale", "void grow"))
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    ids = re.findall(r"@id\((\d+)\)\s*override (\w+): bool;", code)
    names = {
        f"{kernel}_{b}_is_null" for kernel in ("scale", "grow") for b in ("info", "inp")
    }
    assert {name for _, name in ids} == names
    assert len({number for number, _ in ids}) == 4


def test_a_local_of_the_name_is_not_the_buffer(tmp_path):
    source = """extern "C" __global__ void k(const float *inp, float *out) {
    out[0] = inp[0];
    { bool inp = out[1] > 0.0f; if (inp) { out[0] = 5.0f; } }
}
"""
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "is_null" not in code


HELPERS = """#include <metal_stdlib>
using namespace metal;
inline float first(device const float *p) { return p ? *p : 7.0f; }
inline float twice(device const float *q, float x) { return q == nullptr ? x : first(q) + first(q + 1) + x; }
kernel void k(device const float *inp [[buffer(0)]], device float *out [[buffer(1)]]) {
    out[0] = twice(inp, 0.5f);
    if (inp) { out[0] += 1.0f; }
    out[1] = first(inp);
}
"""
CUDA_HELPERS = """__device__ float first(const float *p) { return p ? p[0] : 7.0f; }
__device__ float twice(const float *q, float x) { return q == nullptr ? x : first(q) + first(q + 1) + x; }
extern "C" __global__ void k(const float *inp, float *out) {
    out[0] = twice(inp, 0.5f);
    if (inp) { out[0] += 1.0f; }
    out[1] = first(inp);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("source, suffix", [(HELPERS, ".metal"), (CUDA_HELPERS, ".cu")])
@pytest.mark.parametrize("is_null, expected", [(False, [6.5, 2.0]), (True, [0.5, 7.0])])
def test_a_kernel_tells_its_helpers(
    tmp_path, target, source, suffix, is_null, expected
):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language, code = _specialised(target, code, {"k_inp_is_null": is_null})
    buffers = [("f", [2.0, 3.0]), ("f", [0.0, 0.0])]
    *_read, written = run_code(tmp_path, language, code, buffers, 1)
    assert written == expected


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_a_question_about_a_moved_pointer_has_no_answer(tmp_path, target):
    """The constant answers for the kernel only, and the helper would take the buffer for a bound one."""
    path = tmp_path / "kernel.cu"
    path.write_text(
        """__device__ float first(const float *p) { return p ? p[0] : 7.0f; }
extern "C" __global__ void k(const float *inp, float *out, int n) {
    if (inp) { out[0] = 3.0f; }
    out[1] = first(inp);
    const float *q = inp;
    q += n;
    out[2] = first(q);
}
"""
    )
    with pytest.raises(ValueError):
        crosstl.translate(str(path), backend=target, format_output=False)
