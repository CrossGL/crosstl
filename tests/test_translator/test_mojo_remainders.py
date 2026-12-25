"""``%`` and ``fmod`` have the sign of the dividend in Mojo output, whose own ``%`` has the divisor's."""

import math
import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
RWStructuredBuffer<float> f; RWStructuredBuffer<int> i; RWStructuredBuffer<uint> u;
RWStructuredBuffer<float3> v; RWStructuredBuffer<int3> n; RWStructuredBuffer<int4> m;
[numthreads(1, 1, 1)]
void main() {
    f[0] = fmod(f[1], f[2]);
    f[0] %= 2.0;
    f[3] = f[1] % f[2];
    i[0] = i[1] % i[2];
    i[1] %= 3;
    i[2] = -7 % i[1];
    u[0] = u[1] % 5u;
    v[0] = v[1] % v[2];
    n[0] = n[1] % n[2];
    m[0] = m[1] % 3;
    m[0].xy %= m[1].zw;
}
"""

CUDA = """
extern "C" __global__ void k(double* d, float* f, int* i, unsigned* u, short* s) {
    d[0] = fmod(d[1], d[2]);
    d[1] = fmod(f[1], d[2]);
    f[0] = fmodf(f[1], 2.0f);
    s[0] = s[1] % s[2];
    i[0] = i[1] % u[1];
}
"""


def translate(tmp_path, suffix, source, target="mojo"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("suffix, source", [(".hlsl", HLSL), (".cu", CUDA)])
def test_signed_and_float_remainders_call_the_helper(tmp_path, suffix, source):
    code = translate(tmp_path, suffix, source)
    kept = [line for line in code.splitlines() if " % " in line]
    assert len(kept) == 1 and "u[1]" in kept[0]
    assert "%=" not in code
    if not validators.missing("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("target", ["cuda", "opencl", "rust", "wgsl", "glsl"])
def test_a_remainder_of_loaded_float_vectors_is_not_an_unsigned_one(tmp_path, target):
    code = translate(tmp_path, ".hlsl", HLSL, "opengl" if target == "glsl" else target)
    assert "urem_ones" not in code
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code


@pytest.mark.skipif(shutil.which("mojo") is None, reason="needs Mojo")
def test_the_helper_computes_c_remainders(tmp_path):
    code = translate(tmp_path, ".hlsl", HLSL)
    start = code.index("def _crossgl_remainder[")
    helper = code[start : code.index("\n\n", start)]
    program = tmp_path / "values.mojo"
    program.write_text(
        "from std.math import *\n\n" + helper + "\n\n\ndef main():\n"
        "    print(_crossgl_remainder(Int32(-7), 2), _crossgl_remainder(Float32(-7.5), 2))\n"
        "    print(_crossgl_remainder(SIMD[DType.int32, 4](-7, 7, 7, 3), SIMD[DType.int32, 4](2, -2, 4, 0)))\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["mojo", "run", str(program)], capture_output=True, text=True, timeout=300
    )
    lines = result.stdout.splitlines()
    assert lines == [f"-1 {math.fmod(-7.5, 2)}", "[-1, 1, 3, 3]"], result.stderr
