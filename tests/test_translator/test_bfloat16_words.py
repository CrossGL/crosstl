"""bfloat16 values on targets that have no such type: words of 16 bits, computed on in binary32."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from fractions import Fraction

import pytest

import crosstl
from crosstl.translator.semantics import bfloat16_values
from crosstl.translator.semantics.bfloat16_values import Bfloat16UnsupportedError
from tests.test_translator.test_atomic_load_forms import _binary
from tests.test_translator.test_slang_value_resizes import run_compute
from tools.coverage import validators

TARGETS = ("cuda", "hip", "mojo", "opencl", "rust", "slang", "wgsl")
KERNEL = """#include <cuda_bf16.h>
template <typename T> __device__ T square(T x) { return x * x; }
template <typename T> __device__ void put(const T* from, float* to, unsigned int at) { to[at] = (float)square(from[0]); }
extern "C" __global__ void k(float* o, const float* a) {
  __nv_bfloat16 x = __float2bfloat16(a[0]), y = __nv_bfloat16(a[1]);
  __nv_bfloat16 t[2] = {x, y};
  o[0] = __bfloat162float(x);
  o[1] = (float)(x + y);
  o[2] = (float)(x * y);
  o[3] = (float)(x / y);
  o[4] = (float)hsqrt(x);
  o[5] = (float)square(x);
  o[6] = (float)__nv_bfloat16((int)a[2]);
  o[7] = (float)__nv_bfloat16((unsigned int)a[3] + 1u);
  x += y;
  x = -x;
  o[8] = (float)x;
  o[9] = x < t[0] ? 1.0f : 0.0f;
  o[10] = (float)__hmax(t[0], t[1]);
  o[11] = (float)(int)t[1] + (float)t[0] * 0.5f;
}
"""


def _translate(tmp_path, source, target, name="kernel.cu"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _bfloat16(value):
    """``value`` rounded to the nearest bfloat16, ties to even."""
    if value == 0:
        return value
    exact = Fraction(value)
    unit = Fraction(2) ** (math.frexp(value)[1] - 8)
    if abs(exact) < Fraction(2) ** (math.frexp(value)[1] - 1):
        unit /= (
            2  # The conversion to float inside frexp had reached the next power of two.
        )
    return float(round(exact / unit) * unit)


@pytest.mark.parametrize("target", TARGETS)
def test_operations_translate(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    assert "bfloat162" not in code and "bfloat16 " not in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["slang", "wgsl"])
def test_operations_round_once(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    binary = _binary(tmp_path, target, code)
    inputs = [1.2345, 3.3333, -16842752.0, 4278190080.0]
    x, y = _bfloat16(inputs[0]), _bfloat16(inputs[1])
    outputs = run_compute(tmp_path, binary, [("f", [0.0] * 12), ("f", inputs)])[0]
    total = _bfloat16(x + y)
    assert list(outputs) == [
        x,
        total,
        _bfloat16(x * y),
        _bfloat16(x / y),
        _bfloat16(math.sqrt(x)),
        _bfloat16(x * x),
        _bfloat16(inputs[2]),
        _bfloat16(inputs[3] + 1),
        -total,
        1.0,
        y,
        3 + x * 0.5,
    ]


def test_generic_functions_compute_on_values(tmp_path):
    """The words of a bfloat16 are no integers to multiply, so each type gets its own copy of a generic function."""
    source = (
        KERNEL[: KERNEL.index("extern")]
        + 'extern "C" __global__ void a(const __nv_bfloat16* f, float* t) { put(f, t, 0); }\n'
        + 'extern "C" __global__ void b(const unsigned short* f, float* t) { put(f, t, 0); }\n'
    )
    for target in ("cuda", "hip"):
        code = _translate(tmp_path, source, target)
        assert "square_bfloat16(from[0])" in code
        assert (
            "cgl_float_to_bfloat16((cgl_bfloat16_to_float(x) * cgl_bfloat16_to_float(x)))"
            in code
        )
        assert "return (x * x);" in code, "the 16-bit integers multiply as integers"


def test_vectors_members_and_buffers_keep_their_layout(tmp_path):
    code = _translate(
        tmp_path,
        """struct Pair { __nv_bfloat16 a; __nv_bfloat162 v; };
extern "C" __global__ void k(Pair* p, __nv_bfloat162* z) {
  p[0].v = __hadd2(p[1].v, z[0]);
  p[0].a = p[1].v.y;
  z[1].x = __nv_bfloat16(2.0f);
}
""",
        "cuda",
    )
    assert "unsigned short a;" in code and "ushort2 v;" in code
    assert "ushort2* z" in code
    assert "p[0].a = p[1].v.y;" in code
    assert "z[1].x = static_cast<unsigned short>(16384u);" in code
    assert "cgl_float_to_bfloat16_2(" in code


def test_operations_between_lanes_move_the_words(tmp_path):
    source = """shader S { compute {
        RWStructuredBuffer<bfloat16> a @binding(0);
        void main() { bfloat16 x = a[0]; a[1] = WaveReadLaneFirst(x); }
    } }"""
    code = _translate(tmp_path, source, "wgsl", "kernel.cgl")
    assert "subgroupBroadcastFirst(x)" in code
    assert "cgl_float_to_bfloat16" not in code


@pytest.mark.parametrize(
    "statement, what",
    [
        ("bfloat16 x = a[0]; float y = WaveActiveSum(x);", "'WaveActiveSum'"),
        ("bfloat16 x = a[0]; bool y = WaveActiveAllEqual(x);", "'WaveActiveAllEqual'"),
        ("bfloat16 x = a[0]; o[0] = WaveActiveSum(x);", "'WaveActiveSum'"),
        ("bfloat16 x = a[0]; o[0] = frexp(x, e);", "'frexp'"),
    ],
)
def test_operations_with_unknown_rounding_are_refused(tmp_path, statement, what):
    source = f"""shader S {{ compute {{
        RWStructuredBuffer<bfloat16> a @binding(0);
        RWStructuredBuffer<bfloat16> o @binding(1);
        void main() {{ int e = 0; {statement} }}
    }} }}"""
    with pytest.raises(Bfloat16UnsupportedError, match=what):
        _translate(tmp_path, source, "cuda", "kernel.cgl")


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_conversions_round_to_the_nearest_value(tmp_path):
    names = {"uint16": "unsigned short", "uint64": "unsigned long long", "int64": "long long", "uint": "unsigned"}  # fmt: skip
    functions = "\n".join(
        text for _result, _operand, text, _uses in bfloat16_values._HELPERS.values()
    )
    source = tmp_path / "check.cpp"
    source.write_text(
        "#include <cmath>\n#include <cstdio>\n#include <cstring>\n"
        + "".join(f"typedef {real} t_{name};\n" for name, real in names.items())
        + "".join(f"#define {name} t_{name}\n" for name in names)
        + "static uint asuint(float v) { uint u; memcpy(&u, &v, 4); return u; }\n"
        "static float asfloat(uint u) { float v; memcpy(&v, &u, 4); return v; }\n"
        "using std::abs;\n" + functions + "\n"
        "int main() {\n  double d; long long i; unsigned long long u;\n"
        '  while (scanf("%la %lld %llu", &d, &i, &u) == 3)\n'
        '    printf("%u %u %u %u %u %u\\n", cgl_float_to_bfloat16((float)d), cgl_double_to_bfloat16(d),\n'
        "           cgl_int_to_bfloat16((int)i), cgl_uint_to_bfloat16((uint)u),\n"
        "           cgl_int64_to_bfloat16(i), cgl_uint64_to_bfloat16(u));\n}\n"
    )
    program = tmp_path / "check"
    subprocess.run(["g++", "-O1", "-o", str(program), str(source)], check=True)
    # Each value is on a midpoint of two bfloat16 values or the least step beside one.
    integers = [0, 1, 255, 256, 257, 383, 384, 385]
    for power in range(9, 63):
        for lead in (0x101, 0x103, 0x1FF):
            middle = lead << (power - 8)
            integers += [middle - 1, middle, middle + 1]
    integers = [item for item in integers if item < 1 << 63]
    doubles = [
        sign * item * scale * (1 + step)
        for sign in (1, -1)
        for item in (1.00390625, 1.01171875, 1.99609375, 1.5)
        for scale in (1.0, 2.0**-100, 2.0**100)
        for step in (0.0, 2.0**-40, -(2.0**-40), 2.0**-20)
    ]
    count = max(len(integers), len(doubles))
    rows = [
        (
            doubles[index % len(doubles)],
            integers[index % len(integers)] * (-1) ** index,
            integers[index % len(integers)],
        )
        for index in range(count)
    ]
    output = subprocess.run(
        [str(program)],
        input="\n".join(f"{d.hex()} {i} {u}" for d, i, u in rows),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()

    def word(value):
        bits = struct.unpack("<I", struct.pack("<f", _bfloat16(value)))[0]
        assert bits & 0xFFFF == 0
        return bits >> 16

    for (d, i, u), line in zip(rows, output):
        single, double, int32, uint32, int64, uint64 = map(int, line.split())
        assert single == word(struct.unpack("f", struct.pack("f", d))[0]), d
        assert double == word(d), d
        assert int64 == word(i), i
        assert uint64 == word(u), u
        if abs(i) < 1 << 31:
            assert int32 == word(i), i
        if u < 1 << 32:
            assert uint32 == word(u), u
