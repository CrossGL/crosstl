"""Buffers whose name is a word of CrossGL, a type of the target or a function that a kernel calls."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

WORDS = {
    "crossgl": "box mesh compute fn let trait object domain vertex string".split(),
    "types": "f32 u32 vec3 mat4 uint array texture_2d".split(),
    "functions": "min max select abs step dot mix sqrt".split(),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("group", WORDS)
def test_buffers_may_have_any_name(tmp_path, group, target):
    names = WORDS[group]
    parameters = ", ".join(f"const float* {name}" for name in names)
    total = " + ".join(f"{name}[i]" for name in names)
    source = f"""
__global__ void other(float* total, int n) {{
    total[0] = fminf(fmaxf(total[1], total[2]), fabsf(total[3])) + sqrtf(total[4]);
}}
__global__ void run(float* total, {parameters}) {{
    int i = threadIdx.x;
    float sum = {total};
    total[i] = sum > 0.0f ? sum : -1.0f;
}}
"""
    total, *_rest = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [0.0]), *(("f", [2.0**index]) for index in range(len(names)))],
        1,
        suffix=".cu",
        entry_point="run",
    )
    assert total == [2.0 ** len(names) - 1.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", ["box", "f32", "min"])
def test_opencl_and_mojo_buffers_may_have_any_name(tmp_path, name, target):
    programs = {
        ".cl": (
            f"__kernel void run(__global const float* {name}, __global float* out) {{"
            f" out[0] = fmin({name}[0], 2.0f); }}"
        ),
        ".mojo": (
            f"fn run({name}: UnsafePointer[Float32, ImmutAnyOrigin], out_: UnsafePointer[Float32, MutAnyOrigin]):\n"
            f"    var i = Int(global_idx.x)\n    out_[i] = {name}[i] * 0.5\n"
        ),
    }
    for suffix, source in programs.items():
        _, out = kernel_values(
            tmp_path, source, target, [("f", [4.0]), ("f", [0.0])], 1, suffix=suffix
        )
        assert out == [2.0]
