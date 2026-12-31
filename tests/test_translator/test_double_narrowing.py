"""Double arithmetic is written in float for targets without a double type where the result is the same."""

from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.semantics.double_narrowing import _binary32, _Narrowing

from .double_values import has_no_double

SOURCE = """RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<int> n : register(u1);
static const float scaled = (float)(137.2L / 180.0L * 6.283185307179586);
float half_of(float v) {{ return v * 0.5L; }}
[numthreads(1, 1, 1)]
void main() {{
  {body}
}}
"""


def _translate(tmp_path, body, target):
    path = tmp_path / "doubles.hlsl"
    path.write_text(SOURCE.format(body=body))
    return crosstl.translate(str(path), backend=target, format_output=False)


def _compact(text):
    return "".join(text.split())


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("o[0] = scaled;", "scaled=float(4.7891836)"),
        ("o[0] = half_of(o[1]);", "returnv*0.5"),
        ("o[0] = (float)(1.0L / 255);", "o[0]=float(0.003921569)"),
        ("o[0] = 0.1L;", "o[0]=0.1;"),
        ("o[0] = -0.1L;", "o[0]=-0.1;"),
        ("o[0] = float3((float)1e-6L, 0, 0).x;", "float(1e-06)"),
        ("n[0] = (int)-3.7L;", "n[0]=int(-3)"),
        ("o[0] = o[1] * 3.0L;", "o[0]=o[1]*3.0;"),
        ("o[0] = (float)(o[1] / 3.0L);", "float(o[1]/3.0)"),
        ("o[0] *= 3.0L;", "o[0]*=3.0;"),
        ("o[0] = o[1] + (o[2] > 1 ? 1.5L : 2.0L);", "?1.5:2.0"),
        ("if (o[1] <= 0.5L) o[0] = 1;", "o[1]<=0.5"),
        ("if (o[1] < 0.1L) o[0] = 1;", "o[1]<0.1"),
        ("if (0.1L < o[1]) o[0] = 1;", "0.099999994<o[1]"),
        ("if (o[1] < o[2] * (asfloat(1077936128u) - 1.0L)) o[0] = 1;", "o[2]*2.0"),
    ],
)
def test_the_same_result_is_computed_in_float(tmp_path, body, expected):
    text = _compact(_translate(tmp_path, body, "metal"))
    assert expected in text
    assert "double" not in text


@pytest.mark.parametrize(
    "body",
    [
        "o[0] = o[1] * 0.1L;",
        "o[0] *= 0.1L;",
        "o[0] = o[1] * 3.0L + o[2];",
        "if (o[1] < o[2] * 3.0L) o[0] = 1;",
        "if (o[1] == 0.1L) o[0] = 1;",
        "double d = o[1]; o[0] = d;",
    ],
)
def test_an_operation_that_needs_double_is_computed_in_integers(tmp_path, body):
    code = _translate(tmp_path, body, "metal")
    assert "cgl_double_" in code
    assert has_no_double(code)


def test_a_target_with_double_keeps_it(tmp_path):
    text = _compact(_translate(tmp_path, "o[0] = o[1] * 0.5L;", "opengl"))
    assert "double(o[1])*0.5lf" in text


@pytest.mark.skipif(shutil.which("naga") is None, reason="needs naga")
def test_wgsl_output_is_valid(tmp_path):
    path = tmp_path / "doubles.wgsl"
    path.write_text(
        _translate(tmp_path, "if (o[1] < 0.1L) o[0] = scaled * 0.5L;", "wgsl")
    )
    result = subprocess.run(["naga", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _value(literal):
    if isinstance(literal, A.UnaryOpNode):
        return -_value(literal.operand)
    return _binary32(literal.value)


def _floats_near(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return [
        struct.unpack("<f", struct.pack("<I", bits + step))[0] for step in range(-3, 4)
    ]


def test_a_bound_compares_as_the_constant_does():
    compare = {
        "<": float.__lt__,
        "<=": float.__le__,
        ">": float.__gt__,
        ">=": float.__ge__,
    }
    narrowing = _Narrowing(A.ShaderNode("main", A.ExecutionModel.GRAPHICS_PIPELINE))
    generator = random.Random(1)
    for _ in range(500):
        constant = generator.uniform(-1, 1) * 10.0 ** generator.randint(-30, 30)
        literal = A.LiteralNode(constant, A.PrimitiveType("double"))
        for op, holds in compare.items():
            bound = _value(narrowing.bound(literal, op))
            for value in _floats_near(constant):
                assert holds(value, bound) == holds(value, constant)


def test_one_operation_rounded_twice_is_rounded_once():
    """The rule for ``float(a op b)``, checked against exact arithmetic."""
    from fractions import Fraction

    generator = random.Random(2)
    for _ in range(2000):
        a, b = (_binary32(generator.uniform(-100, 100)) for _ in range(2))
        for exact, computed in (
            (Fraction(a) * Fraction(b), a * b),
            (Fraction(a) + Fraction(b), a + b),
            (Fraction(a) / Fraction(b), a / b),
        ):
            rounded = _binary32(computed)
            step = math.ulp(rounded) * 2**29
            assert abs(Fraction(rounded) - exact) <= Fraction(step) / 2
