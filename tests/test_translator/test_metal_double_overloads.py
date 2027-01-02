"""Only exact calls may retire unused CUDA or HIP helpers before Metal lowering."""

import re
import shutil
import struct

import pytest

import crosstl
from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_copies import _translate

HELPERS = """
__device__ int pick(int x, int y) { return x | y; }
__device__ float pick(float x, float y) { return x + y; }
__device__ double pick(double x, double y) { return x * y; }
__device__ unsigned char pick(unsigned char x, unsigned char y) { return x ^ y; }
__device__ unsigned pick(unsigned x, unsigned y) { return x - y; }
"""
KERNEL = """
extern "C" __global__ void gather(const float* a, const float* b, float* out) {
    unsigned i = threadIdx.x;
    float x = a[i], y = b[i];
    out[i] = pick(x, y) + pick(a[i], b[i]);
}
"""
SOURCE = HELPERS + KERNEL


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_exact_calls_keep_one_definition(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert len(re.findall(r"^\w+ pick\(", code, re.MULTILINE)) == 1
    assert "float pick(" in code and "return x + y;" in code
    assert "double" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "scalar,operator,metal",
    [("unsigned char", "^", "uchar"), ("unsigned", "-", "uint")],
)
def test_distinguish_narrow_integers(tmp_path, suffix, scalar, operator, metal):
    code = _translate(tmp_path, suffix, HELPERS + KERNEL.replace("float", scalar))
    assert re.findall(r"^(\w+) pick\(", code, re.MULTILINE) == [metal]
    assert operator in code.split(f"{metal} pick(", 1)[1].split("}", 1)[0]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_entry_selection_retries_only_reachable_calls(tmp_path, suffix):
    path = tmp_path / ("two." + suffix)
    path.write_text(
        SOURCE + KERNEL.replace("float", "double").replace("gather", "product")
    )
    code = crosstl.translate(
        str(path), backend="metal", entry_point="gather", format_output=False
    )
    assert "float pick(" in code and "return x + y;" in code
    for entry in (None, "product"):
        code = crosstl.translate(
            str(path), backend="metal", entry_point=entry, format_output=False
        )
        assert "return cgl_double_mul(x, y);" in code
        assert has_no_double(code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "use",
    [
        "double z = a[i]; out[i] += pick(z, z);",
        "{ double x = a[i]; double y = b[i]; out[i] += pick(x, y); }",
        "short z = i; out[i] += pick(z, z);",
    ],
)
def test_a_second_call_takes_its_own_overload(tmp_path, suffix, use):
    source = SOURCE.replace("pick(a[i], b[i]);", "pick(a[i], b[i]); " + use)
    assert has_no_double(_translate(tmp_path, suffix, source))
    buffers = [("f", [1.5, -2.0, 4.0]), ("f", [3.0, 0.5, -8.0]), ("f", [0.0] * 3)]
    assert_same_values(tmp_path, source, buffers, 3, "." + suffix)


def _example():
    def pack(values):
        return struct.pack("<64f", *values)

    a = [i - 32.5 for i in range(64)]
    b = [3 * (i % 7) - 4 for i in range(64)]
    buffers = {"a": pack(a), "b": pack(b), "out": bytes([0x55]) * 280}
    expected = dict(
        buffers, out=pack([2 * (x + y) for x, y in zip(a, b)]) + buffers["out"][256:]
    )
    return buffers, expected


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_metal_selected_overload(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_execute_selected_overload_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("gather." + suffix)
    path.write_text(SOURCE)
    target = ct._target_program(
        str(path),
        "metal",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
