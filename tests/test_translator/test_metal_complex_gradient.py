"""Complex tanh gradients from the two paths of the MLX unary VJP test."""

import cmath
import itertools
import json
import math

import pytest

from tests.test_translator.test_metal_precise_math_namespace import (
    METAL_FLAGS,
    _skip_without_native,
    _words,
)
from tests.test_translator.test_metal_precise_trig import (
    GUARD,
    _bits,
    _execute,
    _float,
)
from tests.test_translator.test_metal_precise_trig import _inputs as trig_inputs
from tests.test_translator.test_metal_precise_trig import _translate

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void gradient(device const uint* values [[buffer(0)]],
                     device uint* results [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(values[4 * i]);
    float y = as_type<float>(values[4 * i + 1]);
    float u = as_type<float>(values[4 * i + 2]);
    float v = as_type<float>(values[4 * i + 3]);

    // cotangent * conj(1 - tanh(z)^2), using the complex polar power.
    float a = metal::precise::tanh(x);
    float b = metal::precise::tan(y);
    float t = a * b;
    float den = 1.0f + t * t;
    float re = (a + b * t) / den;
    float im = (b - a * t) / den;
    float phase = 2.0f * metal::atan2(im, re);
    float m = metal::max(metal::abs(re), metal::abs(im));
    float ratio = metal::min(metal::abs(re), metal::abs(im)) / m;
    float norm = m * metal::precise::sqrt(1.0f + ratio * ratio);
    float mag = metal::exp(2.0f * metal::log(norm));
    float p = 1.0f - mag * metal::precise::cos(phase);
    float q = mag * metal::precise::sin(phase);

    // conj(conj(cotangent) / cosh(z)^2), using Cartesian division.
    float r = metal::precise::cosh(x) * metal::precise::cos(y);
    float s = metal::precise::sinh(x) * metal::precise::sin(y);
    float h = r * r - s * s;
    float k = r * s + s * r;
    float d = h * h + k * k;
    results[8 * i] = as_type<uint>((u * h - v * k) / d);
    results[8 * i + 1] = as_type<uint>((v * h + u * k) / d);
    results[8 * i + 2] = as_type<uint>(u * p - v * q);
    results[8 * i + 3] = as_type<uint>(u * q + v * p);
    results[8 * i + 4] = as_type<uint>(re);
    results[8 * i + 5] = as_type<uint>(im);
    results[8 * i + 6] = as_type<uint>(r);
    results[8 * i + 7] = as_type<uint>(s);
}
"""

# Single-precision samples from test_complex_unary_vjps (MLX 0.32.4, seed 0).
# Keep the cotangent complex so omitting the conjugation changes the result.
SAMPLES = (
    (-0.39725742, -0.7968796, -0.9895308, 0.22623073),
    (-0.25193283, 1.4874035, 0.41730946, 0.55335814),
    (0.028482437, -0.9831834, 0.041816153, -0.76698154),
    (-0.028850336, 0.21706961, -0.30670658, 0.06930115),
    (0.023510937, -0.023153922, -0.86208534, 0.71721494),
    (0.09687028, 1.5654311, 1.1062686, -0.5155006),
    (-0.59681296, 2.2711332, 0.25106865, 0.0239345),
    (0.8942936, 1.564818, 0.08512385, -0.47481504),
    (0.043139014, -1.7030814, -0.96882474, 0.6372953),
)


def _samples():
    yield from SAMPLES
    # Approach the two nearest poles from each quadrant, with a nonzero
    # real component. Include small real arguments where exp(x)-1 cancels.
    for x, y in itertools.product(
        (0.0078125, 0.025, 0.05, 0.12, 0.8, 1.6),
        (0.125, 0.875, 1.5, 1.5625, 1.58, 1.625, 2.25),
    ):
        for sx, sy in itertools.product((-1, 1), repeat=2):
            yield sx * x, sy * y, 1.25, -0.625


def _check_gradient(inputs, words):
    assert len(words) == 2 * len(inputs)
    for i in range(0, len(inputs), 4):
        x, y, u, v = map(_float, inputs[i : i + 4])
        z, cotangent = complex(x, y), complex(u, v)
        derivative = cotangent * (1 / cmath.cosh(z) ** 2).conjugate()
        row = list(map(_float, words[2 * i : 2 * i + 8]))
        vjp, power, tanh, cosh = (complex(*row[j : j + 2]) for j in range(0, 8, 2))
        for label, actual, expected in (
            ("tanh", tanh, cmath.tanh(z)),
            ("cosh", cosh, cmath.cosh(z)),
            ("division", vjp, derivative),
            ("power", power, derivative),
            ("gradient", vjp, power),
        ):
            # MLX allclose uses atol + rtol * abs(expected).
            assert abs(actual - expected) <= 1e-5 * (1 + abs(expected)), (
                label,
                z,
                cotangent,
                actual,
                expected,
                row,
            )


def test_complex_tanh_gradient_executes(tmp_path):
    target = _skip_without_native({"directx", "opengl", "metal"})
    inputs = [_bits(x) for case in _samples() for x in case]
    source = _translate(tmp_path, SOURCE, target)

    def check_outputs(actual, expected):
        (tmp_path / "readback.json").write_text(
            json.dumps({"inputs": inputs, "results": actual}), encoding="utf-8"
        )
        _check_gradient(inputs, _words(actual, expected))

    _execute(
        tmp_path / target,
        target,
        source,
        inputs,
        [0] * (2 * len(inputs)) + GUARD,
        metal_entry="gradient",
        metal_compile_flags=METAL_FLAGS,
        check_outputs=check_outputs,
        invocations=len(inputs) // 4,
    )


@pytest.mark.parametrize("lane", range(8))
def test_each_component_affects_the_gradient_check(lane):
    inputs = list(map(_bits, SAMPLES[0]))
    x, y, u, v = map(_float, inputs)
    z = complex(x, y)
    expected = complex(u, v) * (1 - cmath.tanh(z) ** 2).conjugate()
    words = [
        _bits(value)
        for result in (expected, expected, cmath.tanh(z), cmath.cosh(z))
        for value in (result.real, result.imag)
    ]
    _check_gradient(inputs, words)
    words[lane] ^= 1 << 31
    with pytest.raises(AssertionError):
        _check_gradient(inputs, words)


TANGENT = """#include <metal_stdlib>
using namespace metal;
kernel void angles(device const uint* values [[buffer(0)]],
                   device uint* results [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(values[i]);
    float2 pair = metal::precise::tan(float2(x, -x));
    results[3 * i] = as_type<uint>(metal::precise::tan(x));
    results[3 * i + 1] = as_type<uint>(pair.x);
    results[3 * i + 2] = as_type<uint>(pair.y);
}
"""


def test_directx_precise_tangent_at_poles_and_across_exponents(tmp_path):
    target = _skip_without_native({"directx"})
    inputs = trig_inputs() + [_bits(SAMPLES[5][1]), 0x5CC2BEF0]

    def check_outputs(actual, expected):
        words = _words(actual, expected)
        for i, bits in enumerate(inputs):
            value = _float(bits)
            for lane, x in enumerate((value, value, -value)):
                result = words[3 * i + lane]
                if not math.isfinite(x):
                    assert math.isnan(_float(result))
                elif x == 0:
                    assert result == _bits(x)
                else:
                    reference = _bits(math.tan(x))
                    assert result >> 31 == reference >> 31
                    assert abs(result - reference) <= 4, (
                        hex(bits),
                        lane,
                        result,
                        reference,
                    )

    _execute(
        tmp_path / target,
        target,
        _translate(tmp_path, TANGENT, target),
        inputs,
        [0] * (3 * len(inputs)) + GUARD,
        check_outputs=check_outputs,
    )
