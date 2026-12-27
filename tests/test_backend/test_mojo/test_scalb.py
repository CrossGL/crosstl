"""Compare imported std.math.scalb against the binary32 words from Mojo 1.2."""

import shutil

import pytest

import crosstl
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering

_KERNEL = """from max.gpu import global_idx
from std.math import scalb

def probe(xs: UnsafePointer[Float32, MutAnyOrigin], ys: UnsafePointer[Float32, MutAnyOrigin], outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    outp[i] = scalb(xs[i], ys[i])
"""

# Base bits, exponent, expected bits (None for any NaN).
_INF = float("inf")
_CASES = (
    (0x3FC00000, 2, 0x40C00000),
    (0x00000001, 149, 0x3F800000),
    (0x7F000000, -253, 0x00800000),
    (0x00FFFFFF, -1, 0x00800000),
    (0x00800001, -1, 0x00400000),
    (0x00800003, -1, 0x00400002),
    (0xBF800000, -150, 0x80000000),
    (0x80000000, 1e20, 0x80000000),
    (0xBF800000, 1e20, 0xFF800000),
    (0x7F800000, -1e20, 0x7F800000),
    (0x3F800000, 0.5, None),
    (0x3F800000, 65000.5, None),
    (0x3F800000, 2.0**-149, None),
    (0x00000000, _INF, None),
    (0x80000001, _INF, 0xFF800000),
    (0xFF800000, -_INF, None),
    (0xBF800000, -_INF, 0x80000000),
    (0x7FC01234, 2, None),
    (0x3F800000, float("nan"), None),
)


@pytest.mark.parametrize("target", ["glsl", "hlsl", "spirv", "wgsl"])
def test_scalb_preserves_subnormals_signed_zero_and_exceptional_cases(tmp_path, target):
    if not shutil.which("spirv-as") or (
        target != "spirv" and not lowering.can_lower(target)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    path = tmp_path / "probe.mojo"
    path.write_text(_KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assembly = execution.as_spirv(target, code)
    xs, ys, expected = zip(*_CASES)
    buffers = [("I", xs), ("f", ys), ("I", [0xDEADBEEF] * len(xs))]
    _, _, words = _run(tmp_path, env, assembly, buffers, groups=len(xs))
    for word, wanted in zip(words, expected):
        if wanted is None:
            assert (word & 0x7FFFFFFF) > 0x7F800000
        else:
            assert word == wanted
