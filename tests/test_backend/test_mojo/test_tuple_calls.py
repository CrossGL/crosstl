"""``materialize`` of a named constant, ``frexp`` and ``modf`` of Mojo's standard library."""

from __future__ import annotations

import math

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

PROGRAM = """from std.math import *
from max.gpu import global_idx

comptime weights: Array[Float32, 3] = [0.5, 1.0, 4.0]


@fieldwise_init
struct Pose(Copyable, Movable):
    var v: SIMD[DType.float32, 4]
    var n: Int32


def probe(f: UnsafePointer[Float32, MutAnyOrigin], o: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var x: Float32 = f[i]
    var pose = Pose(SIMD[DType.float32, 4](1.0, 2.0, 3.0, x), 0)
    pose.v[1] = 5.0
    var v = pose.v
    var table = materialize[weights]()
    o[0] = v[1]
    o[3] = table[2]
    o[4] = frexp(x)[0]
    o[5] = frexp(x)[1]
    o[6] = modf(x)[0]
    o[7] = modf(x)[1]
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "directx"])
def test_the_values_are_mojos(tmp_path, target):
    for x in (-10.25, 0.0, math.inf):
        _, output = kernel_values(
            tmp_path, PROGRAM, target, [("f", [x]), ("f", [0.0] * 8)], 1, suffix=".mojo"
        )
        mantissa, exponent = math.frexp(x) if math.isfinite(x) else (x, 0)
        assert (output[0], output[3]) == (5, 4)
        assert list(output[4:6]) == [mantissa, exponent]
        if math.isfinite(x):
            assert list(output[6:]) == [math.trunc(x), x - math.trunc(x)]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "rust", "mojo", "metal"])
def test_compilers_accept_them(tmp_path, target):
    path = tmp_path / "kernel.mojo"
    path.write_text(PROGRAM, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code
