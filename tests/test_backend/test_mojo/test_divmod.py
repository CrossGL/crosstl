"""Float32 tuple projections from Mojo 1.2's SIMD.__divmod__, by result bits."""

import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering

_KERNEL = """from max.gpu import global_idx
from std.math import divmod

def probe(xs: UnsafePointer[Float32, MutAnyOrigin], ys: UnsafePointer[Float32, MutAnyOrigin], quotients: UnsafePointer[Float32, MutAnyOrigin], remainders: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    quotients[i] = divmod(xs[i], ys[i])[0]
    remainders[i] = divmod(xs[i], ys[i])[1]
"""

_REFERENCE = """from std.math import divmod
from std.memory import bitcast

def check(x: UInt32, y: UInt32):
    var pair = divmod(bitcast[DType.float32](x), bitcast[DType.float32](y))
    print(bitcast[DType.uint32](pair[0]), bitcast[DType.uint32](pair[1]))

def main():
"""

# Numerator, denominator, quotient, residual. None accepts any NaN.
# For 1 / -0.1 the separately rounded product is 1. A fused subtraction
# leaves a nonzero residual, changing both the quotient and the remainder.
_NAN = 0x7FC01234
_CASES = (
    (0x40E00000, 0x40400000, 0x40000000, 0x3F800000),
    (0xC0E00000, 0x40400000, 0xC0400000, 0x40000000),
    (0x40E00000, 0xC0400000, 0xC0400000, 0xC0000000),
    (0xC0E00000, 0xC0400000, 0x40000000, 0xBF800000),
    (0xC0C00000, 0x40400000, 0xC0000000, 0x00000000),
    (0x00000000, 0xC0400000, 0x80000000, 0x00000000),
    (0x80000000, 0x40400000, 0x80000000, 0x00000000),
    (0x80000000, 0xC0400000, 0x00000000, 0x00000000),
    (0x41100000, 0x00000000, 0x00000000, 0x00000000),
    (0x41100000, 0x80000000, 0x00000000, 0x00000000),
    (0x7F800000, 0x00000000, 0x00000000, 0x00000000),
    (_NAN, 0x00000000, 0x00000000, 0x00000000),
    (0x7F800000, 0x40000000, 0x7F800000, None),
    (0xFF800000, 0x40000000, 0xFF800000, None),
    (0x40000000, 0x7F800000, 0x00000000, None),
    (0x40000000, 0xFF800000, 0xBF800000, None),
    (0xC0000000, 0xFF800000, 0x00000000, None),
    (0xC0000000, 0x7F800000, 0xBF800000, None),
    (_NAN, 0xC0800000, None, None),
    (0x40800000, _NAN, None, None),
    (0x3F800000, 0xBDCCCCCD, 0xC1200000, 0x00000000),
    (0xBF800000, 0x3DCCCCCD, 0xC1200000, 0x00000000),
    (0x3F800000, 0x3DCCCCCD, 0x41200000, 0x00000000),
    (0x3F7FFFFF, 0x3DCCCCCD, 0x41100000, 0x3DCCCCC0),
    (0x41200000, 0xBE99999A, 0xC2080000, 0xBE4CCCF4),
    (0xC1300000, 0x3E4CCCCD, 0xC25C0000, 0x00000000),
    (0x40600000, 0x3F400000, 0x40800000, 0x3F000000),
    (0xC0600000, 0x3F400000, 0xC0A00000, 0x3E800000),
)


def _check(quotients, remainders):
    assert len(quotients) == len(remainders) == len(_CASES)
    for row, q, r in zip(_CASES, quotients, remainders):
        for word, expected in zip((q, r), row[2:]):
            if expected is None:
                assert (word & 0x7FFFFFFF) > 0x7F800000, row
            else:
                assert word == expected, row


def test_divmod_words_against_native_mojo(tmp_path):
    mojo = find_mojo_compiler()
    source = tmp_path / "reference.mojo"
    calls = "".join(f"    check({x}, {y})\n" for x, y, _, _ in _CASES)
    source.write_text(_REFERENCE + calls)
    result = subprocess.run(
        [mojo, str(source)], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    words = list(map(int, result.stdout.split()))
    _check(words[::2], words[1::2])


@pytest.mark.parametrize("target", ["glsl", "hlsl", "spirv", "wgsl", "slang", "rust"])
def test_divmod_words_on_vulkan(tmp_path, target):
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
    xs, ys, _, _ = zip(*_CASES)
    empty = [0xDEADBEEF] * len(xs)
    buffers = [("I", xs), ("I", ys), ("I", empty), ("I", empty)]
    _, _, q, r = _run(tmp_path, env, assembly, buffers, groups=len(xs))
    _check(q, r)
