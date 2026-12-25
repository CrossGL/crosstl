"""Mojo's ``Int8``, ``Int16``, ``UInt8`` and ``UInt16`` arithmetic wraps at the operands' width."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

PROGRAM = """
from max.gpu import global_idx


def probe(a: UnsafePointer[Int32, MutAnyOrigin], o: UnsafePointer[Int32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var x: Int8 = Int8(a[i])
    var y: UInt8 = UInt8(a[i])
    var z: Int16 = Int16(a[i + 1])
    var w: UInt16 = UInt16(a[i + 1])
    o[0] = Int32(x * x)
    o[1] = Int32(y + y)
    o[2] = Int32(z + z)
    o[3] = Int32(w << 1)
    o[4] = Int32(~y)
    o[5] = Int32(-x) + Int32(y - 201)
    o[6] = Int32(x) * Int32(x)
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "directx"])
def test_values_wrap(tmp_path, target):
    _, output = kernel_values(
        tmp_path,
        PROGRAM,
        target,
        [("i", [200, 40000]), ("i", [0] * 7)],
        1,
        suffix=".mojo",
    )
    assert list(output) == [
        (56 * 56) % 256 - (256 if (56 * 56) % 256 > 127 else 0),
        400 % 256,
        (2 * (40000 - 65536)) + 65536,
        80000 % 65536,
        255 - 200,
        56 + 255,
        56 * 56,
    ]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "rust", "mojo", "slang"])
def test_compilers_accept_it(tmp_path, target):
    path = tmp_path / "kernel.mojo"
    path.write_text(PROGRAM, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code
