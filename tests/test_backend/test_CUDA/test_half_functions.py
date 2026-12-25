"""The functions of ``cuda_fp16.h`` that round in a direction, saturate, compare pairs or convert to integers."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

import crosstl
from tests.test_translator.test_atomic_load_forms import _binary
from tests.test_translator.test_slang_value_resizes import run_compute
from tools.coverage import validators

TARGETS = ("cuda", "hip", "opencl", "mojo", "metal", "directx", "slang", "wgsl", "opengl", "vulkan")  # fmt: skip
NAMES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu")  # fmt: skip
SCALARS = {
    "__half2float(__hadd_sat(p, q))": lambda p, q, x: _saturated(p + q),
    "__half2float(__hsub_sat(p, q))": lambda p, q, x: _saturated(p - q),
    "__half2float(__hmul_sat(p, q))": lambda p, q, x: _saturated(p * q),
    "__half2float(__hfma_relu(p, q, p))": lambda p, q, x: _relu(_fma(p, q, p)),
    "__half2float(__float2half_rz(x))": lambda p, q, x: _directed(x, "rz"),
    "__half2float(__float2half_rd(x))": lambda p, q, x: _directed(x, "rd"),
    "__half2float(__float2half_ru(x))": lambda p, q, x: _directed(x, "ru"),
    "(float)__half2short_rn(p)": lambda p, q, x: _integer(np.rint(p), -32768, 32767),
    "(float)__half2ushort_ru(p)": lambda p, q, x: _integer(np.ceil(p), 0, 65535),
    "(float)__half2char_rz(p)": lambda p, q, x: _integer(np.trunc(p), -128, 127),
    "(float)__half2uchar_rz(p)": lambda p, q, x: _integer(np.trunc(p), 0, 255),
    "(float)__half2int_rd(p)": lambda p, q, x: _integer(np.floor(p), -(2**31), 2**31),
    "(float)__half_as_ushort(p)": lambda p, q, x: float(p.view(np.uint16)),
    "__half2float(__int2half_rz((int)x))": lambda p, q, x: _directed(
        math.trunc(x), "rz"
    ),
}
PAIRS = [
    f"__h{name}2" for name in COMPARISONS
]  # each also as a mask and as one truth value
VALUES = [
    (0.5, 0.75, 0.1), (1.5, -2.5, -0.1), (-0.25, 0.25, 70000.0), (2.5, 2.5, -70000.0), (300.5, -1.0, 1e-9),
    (-300.5, 3.0, -1e-9), (65504.0, 1.0, 2049.0), (-0.0, 0.0, 65503.0), (float("nan"), 1.0, 1.0), (0.0, 7.0, 4097.0),
]  # fmt: skip


def _saturated(value):
    return 0.0 if math.isnan(value) else min(max(float(value), 0.0), 1.0)


def _relu(value):
    return value if math.isnan(value) else max(value, 0.0)


def _fma(a, b, c):
    return float(np.float16(float(a) * float(b) + float(c)))


def _directed(value, mode):
    value = float(np.float32(value))
    near = np.float16(value)
    down, up = np.float16(-np.inf), np.float16(np.inf)
    if float(near) > value and (mode == "rd" or (mode == "rz" and value > 0)):
        near = np.nextafter(near, down)
    if float(near) < value and (mode == "ru" or (mode == "rz" and value < 0)):
        near = np.nextafter(near, up)
    return float(near)


def _integer(value, low, high):
    return 0.0 if math.isnan(value) else float(min(max(float(value), low), high))


def _compared(name, a, b):
    unordered = math.isnan(a) or math.isnan(b)
    base = name[:2]
    known = {
        "eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b,
    }[base]  # fmt: skip
    return unordered if unordered and name.endswith("u") else known and not unordered


def _kernel():
    lines = [f"o[n + {i}] = {text};" for i, text in enumerate(SCALARS)]
    at = len(lines)
    for name in PAIRS:
        lines += [
            f"{{ float2 r = __half22float2({name}(u, v)); o[n + {at}] = r.x; o[n + {at + 1}] = r.y; }}",
            f"o[n + {at + 2}] = {name}_mask(u, v) == 0xffff0000u ? 1.0f : 0.0f;",
            f"o[n + {at + 3}] = {name.replace('__h', '__hb')}(u, v) ? 1.0f : 0.0f;",
        ]
        at += 4
    body = "\n    ".join(lines)
    return (
        f"""#include <cuda_fp16.h>
extern "C" __global__ void k(float* o, const float* a) {{
  for (int i = 0; i < {len(VALUES)}; ++i) {{
    float x = a[3 * i + 2];
    __half p = __float2half(a[3 * i]), q = __float2half(a[3 * i + 1]);
    __half2 u = __halves2half2(p, q), v = __halves2half2(q, p);
    int n = i * {at};
    {body}
  }}
}}
""",
        at,
    )


def _expected(a, b, x):
    p, q = np.float16(a), np.float16(b)
    results = [float(rule(p, q, x)) for rule in SCALARS.values()]
    for name in COMPARISONS:
        low, high = _compared(name, p, q), _compared(name, q, p)
        results += [low, high, high and not low, low and high]
    return [float(item) for item in results]


def _translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_the_functions_translate(tmp_path, target):
    code = _translate(tmp_path, _kernel()[0], target)
    name = NAMES.get(target, target)
    if validators.available(name):
        verdict = validators.validate(name, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["opengl", "wgsl", "vulkan"])
def test_values(tmp_path, target):
    source, count = _kernel()
    results = run_compute(
        tmp_path,
        _binary(tmp_path, target, _translate(tmp_path, source, target)),
        [
            ("f", [0.0] * (len(VALUES) * count)),
            ("f", [item for row in VALUES for item in row]),
        ],
    )[0]
    for index, row in enumerate(VALUES):
        got = list(results[index * count : (index + 1) * count])
        for position, (value, wanted) in enumerate(zip(got, _expected(*row))):
            same = value == wanted or (math.isnan(value) and math.isnan(wanted))
            assert same or math.isnan(row[0]) and position == 12, (row, position, value, wanted)  # fmt: skip


@pytest.mark.parametrize("name", ["__low2half(a)", "__high2half(a)"])
@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_lane_of_a_pair_is_read_directly(tmp_path, name, suffix):
    source = f"""__device__ __half lane(__half2 a) {{ return {name}; }}
extern "C" __global__ void k(float* o, const __half2* a) {{ o[0] = __half2float(lane(a[0])); }}
"""
    code = _translate(tmp_path, source, "metal", suffix)
    assert re.search(r"return a_?\.x" if "low" in name else r"return a_?\.y", code)
