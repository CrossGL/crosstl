"""CUDA and HIP output of CrossGL math built-ins on scalar ``f16`` values.

``sqrtf(h)`` of a ``__half`` returns ``float``, so ``h + sqrtf(h)`` mixed a ``__half`` and a ``float`` operand, which
nvcc and hipcc reject as an ambiguous ``operator+``, and ``fmax(h, h)`` or ``isnan(h)`` matched both the ``float`` and
the ``double`` overload. The generators now widen the operands, call the ``float`` function and narrow the result,
and write ``fma`` as ``__hfma``, which rounds once.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

PROGRAM = """
shader main {
    buffer half* values;
    buffer int* flags;
    compute {
        @ numthreads(64, 1, 1)
        void main() {
            uint i = gl_GlobalInvocationID.x;
            half x = values[i];
            half y = values[i + 64u];
            half r = x + sqrt(abs(x));
            r = r + fmax(x, y) + min(x, y) + floor(y) + exp2(x) + pow(x, y);
            r = r + fma(x, y, r) + inversesqrt(abs(y)) + roundEven(x) + atan(y, x);
            values[i] = r;
            flags[i] = (isnan(x) ? 1 : 0) + (isinf(y) ? 2 : 0);
        }
    }
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "half_math.cgl"
    path.write_text(PROGRAM)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code, backend):
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [shutil.which("hipcc"), "-std=c++17", "--offload-arch=gfx1100"]
        command += ["-c", "out.hip"]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_scalar_half_math_widens_and_narrows(tmp_path, backend):
    code = _translate(tmp_path, backend)

    for expected in (
        "__float2half(sqrtf(__half2float(__float2half(fabsf(__half2float(x))))))",
        "__float2half(fmaxf(__half2float(x), __half2float(y)))",
        "__float2half(fminf(__half2float(x), __half2float(y)))",
        "__float2half(floorf(__half2float(y)))",
        "__float2half(exp2f(__half2float(x)))",
        "__float2half(powf(__half2float(x), __half2float(y)))",
        "__hfma(x, y, r)",
        "__float2half(rintf(__half2float(x)))",
        "__float2half(atan2f(__half2float(y), __half2float(x)))",
        "isnan(__half2float(x))",
        "isinf(__half2float(y))",
    ):
        assert expected in code, expected
    _compile(tmp_path, code, backend)
