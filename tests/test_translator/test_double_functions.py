"""Built-in functions of ``double``, which HLSL declares for ``float`` only and SPIR-V output used to refuse.

DXC converts a ``double`` operand of ``floor``, ``sqrt``, ``length`` or ``isinf`` to ``float`` with a warning at most.
HLSL output calls functions that compute in ``double`` instead. GLSL.std.450's ``Floor``, ``Sqrt`` and their like take
64-bit operands, and no target has ``degrees`` of ``double`` but the generators' own forms. The values are checked on
a software driver against Python's, whose ``float`` is a binary64.
"""

import math
import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("directx", "opengl", "vulkan", "slang")

SOURCE = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { double d[]; };
void main() {
    double x = d[0], y = d[1], z = d[2];
    dvec3 a = dvec3(x, y, z), b = dvec3(z, x, 2.0 * y);
    BODY
}
"""
X, Y, Z = 2.7182818284590452, 1000000000.3, -0.1234567890123456
A, B = (X, Y, Z), (Z, X, 2.0 * Y)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _scaled(a, factor):
    return [x * factor for x in a]


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _refract(i, n, eta):
    d = _dot(n, i)
    k = 1.0 - eta * eta * (1.0 - d * d)
    return [eta * p - (eta * d + math.sqrt(k)) * q for p, q in zip(i, n)]


SCALARS = {
    "floor(y)": math.floor(Y),
    "ceil(y)": math.ceil(Y),
    "trunc(y * -1.0LF)": -math.floor(Y),
    "round(y)": round(Y),
    "roundEven(y + 0.5LF)": round(Y + 0.5),
    "fract(y)": Y % 1.0,
    "sqrt(x)": math.sqrt(X),
    "inversesqrt(y)": 1.0 / math.sqrt(Y),
    "mod(y, x)": Y - X * math.floor(Y / X),
    "mix(x, y, x)": X * (1.0 - X) + Y * X,
    "step(y, y + 1.0e-6LF)": 1.0,
    "step(y + 1.0e-6LF, y)": 0.0,
    "smoothstep(0.0LF, y, y * 0.3LF)": _smooth(0.3),
    "isinf(y * y * y * y * y) ? 1.0LF : 2.0LF": 2.0,
    "isnan(z) ? 1.0LF : 2.0LF": 2.0,
    "isnan(sqrt(z)) ? 1.0LF : 2.0LF": 1.0,
    "ldexp(z, -900)": math.ldexp(Z, -900),
    "sign(z)": -1.0,
    "dot(a, b)": _dot(A, B),
    "length(a)": math.sqrt(_dot(A, A)),
    "length(z)": abs(Z),
    "distance(a, b)": math.dist(A, B),
}
VECTORS = {
    "floor(a)": [math.floor(v) for v in A],
    "sqrt(abs(a))": [math.sqrt(abs(v)) for v in A],
    "normalize(a)": _scaled(A, 1.0 / math.sqrt(_dot(A, A))),
    "cross(a, b)": [
        A[1] * B[2] - B[1] * A[2],
        A[2] * B[0] - B[2] * A[0],
        A[0] * B[1] - B[0] * A[1],
    ],
    "reflect(a / y, b / y)": [
        i / Y - 2.0 * _dot(A, B) / Y / Y * n / Y for i, n in zip(A, B)
    ],
    "refract(a / y, b / y, 0.5LF)": _refract(
        _scaled(A, 1.0 / Y), _scaled(B, 1.0 / Y), 0.5
    ),
    "faceforward(a, b, a)": [math.copysign(1.0, -_dot(A, B)) * v for v in A],
    "mix(a, b, dvec3(0.25LF))": [p * 0.75 + q * 0.25 for p, q in zip(A, B)],
}


def _values(tmp_path, target, statements, count):
    source = SOURCE.replace("BODY", "\n    ".join(statements))
    buffers = [("d", [X, Y, Z] + [0.0] * count)]
    (values,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=".comp")
    return values[3:]


def _check(expected, values):
    for (name, want), got in zip(expected, values):
        assert got == pytest.approx(want, rel=1e-14, abs=1e-300), name


@pytest.mark.parametrize("target", TARGETS)
def test_functions_of_one_double(tmp_path, target):
    statements = [f"d[{3 + i}] = {name};" for i, name in enumerate(SCALARS)]
    _check(SCALARS.items(), _values(tmp_path, target, statements, len(SCALARS)))


@pytest.mark.parametrize("target", TARGETS)
def test_functions_of_double_vectors(tmp_path, target):
    statements, expected = [], []
    for name, values in VECTORS.items():
        for lane, value in zip("xyz", values):
            statements.append(f"d[{3 + len(expected)}] = ({name}).{lane};")
            expected.append((f"{name}.{lane}", value))
    _check(expected, _values(tmp_path, target, statements, len(expected)))


@pytest.mark.parametrize("target", TARGETS)
def test_functions_that_split_a_double(tmp_path, target):
    statements = [
        "int e; d[3] = frexp(y, e); d[4] = double(e);",
        "double whole; d[5] = modf(y, whole); d[6] = whole;",
        "d[7] = frexp(z, e); d[8] = double(e);",
    ]
    if target == "slang":
        statements[1] = "double whole = trunc(y); d[5] = y - whole; d[6] = whole;"
    mantissa, exponent = math.frexp(Y)
    low, small = math.frexp(Z)
    part, whole = math.modf(Y)
    got = _values(tmp_path, target, statements, 6)
    assert got == [mantissa, exponent, part, whole, low, small]


CUDA = """extern "C" __global__ void k(const double* a, double* o, float* f) {
    unsigned int i = threadIdx.x;
    o[0] = erf(a[0]);
    o[1] = erfc(a[1]);
    o[2] = log10(a[2]);
    o[3] = cbrt(a[2]);
    o[4] = hypot(a[0], a[1]);
    o[5] = logb(a[2]);
    o[6] = rint(a[2] / 4.0) + floor(a[1]) + ceil(a[1]) + trunc(a[2]);
    f[0] = sqrtf(f[1]) + floorf(f[1]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_c_functions_of_doubles(tmp_path, target):
    a = [0.7312345678901234, 1.5123456789012345, 12345678901.75]
    got = kernel_values(
        tmp_path,
        CUDA,
        target,
        [("d", a), ("d", [0.0] * 7), ("f", [0.0, 6.25])],
        1,
        suffix=".cu",
    )
    want = [
        math.erf(a[0]),
        math.erfc(a[1]),
        math.log10(a[2]),
        a[2] ** (1.0 / 3.0),
        math.hypot(a[0], a[1]),
        33.0,
        round(a[2] / 4.0) + 1.0 + 2.0 + 12345678901.0,
    ]
    assert got[1] == pytest.approx(want, rel=1e-14)
    assert got[2][0] == 8.5


def _hlsl(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_hlsl_never_rounds_a_double_operand_to_float(tmp_path):
    names = [f"d[{3 + i}] = {name};" for i, name in enumerate(SCALARS)]
    names += [f"d[40] = ({name}).x;" for name in VECTORS]
    code = _hlsl(tmp_path, SOURCE.replace("BODY", "\n    ".join(names)), ".comp")
    if not shutil.which("dxc") or not validators.available("hlsl"):
        pytest.skip("needs DXC")
    shader = tmp_path / "shader.hlsl"
    shader.write_text(code)
    command = ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-Fo", str(tmp_path / "o")]
    result = subprocess.run([*command, str(shader)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "larger type 'double" not in result.stderr


def test_hlsl_programs_keep_their_own_functions(tmp_path):
    source = """RWStructuredBuffer<double> d : register(u0);
[numthreads(1, 1, 1)]
void main() { d[0] = sqrt(d[1]) + floor(d[2]); }
"""
    code = _hlsl(tmp_path, source, ".hlsl")
    assert re.search(r"sqrt\(d\[1\]\) \+ floor\(d\[2\]\)", code)


def test_floats_keep_the_functions_of_hlsl(tmp_path):
    source = SOURCE.replace("double d[]", "float d[]").replace("LF", "")
    source = source.replace("double", "float").replace("dvec3", "vec3")
    body = "d[3] = floor(x) + sqrt(y) + length(a) + fract(z) + float(isinf(x));"
    code = _hlsl(tmp_path, source.replace("BODY", body), ".comp")
    assert "floor(x)" in code and "length(a)" in code and "cgl_rule" not in code


BITS = """extern "C" __global__ void k(const double* a, double* o) {
    for (int i = 0; i < 6; i++) {
        o[i] = nextafter(a[i], a[(i + 1) % 6]);
        o[6 + i] = copysign(a[i], a[(i + 1) % 6]);
        o[12 + i] = (double)ilogb(a[i]);
        o[18 + i] = sinpi(a[i]);
        o[24 + i] = cospi(a[i]);
        o[30 + i] = normcdf(a[i]);
    }
}
"""
BIT_VALUES = [1.0, -0.25, 0.0, 2.0**-1030, -7.3712345678901234, 4.5e15 + 0.5]


def _sinpi(x):
    rest = math.fmod(x, 2.0)
    quadrant = round(rest * 2.0)
    part = math.pi * (rest - quadrant / 2.0)
    return [math.sin(part), math.cos(part), -math.sin(part), -math.cos(part)][
        quadrant % 4
    ]


def _cospi(x):
    rest = abs(math.fmod(x, 2.0))
    quadrant = round(rest * 2.0)
    part = math.pi * (rest - quadrant / 2.0)
    return [math.cos(part), -math.sin(part), -math.cos(part), math.sin(part)][
        quadrant % 4
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_c_functions_on_the_words_of_doubles(tmp_path, target):
    pairs = list(zip(BIT_VALUES, BIT_VALUES[1:] + BIT_VALUES[:1]))
    want = [_next_after(x, y) for x, y in pairs]
    want += [math.copysign(x, y) for x, y in pairs]
    want += [math.frexp(x)[1] - 1.0 if x else -(2.0**31) for x in BIT_VALUES]
    want += [_sinpi(x) for x in BIT_VALUES]
    want += [_cospi(x) for x in BIT_VALUES]
    want += [0.5 * math.erfc(-x / math.sqrt(2.0)) for x in BIT_VALUES]
    buffers = [("d", BIT_VALUES), ("d", [9.0] * 36)]
    got = kernel_values(tmp_path, BITS, target, buffers, 1, suffix=".cu")[1]
    assert got[:18] == want[:18]
    assert got[18:] == pytest.approx(want[18:], rel=1e-14, abs=1e-16)


def _next_after(x, y):
    """The number next to ``x`` towards ``y``; Python 3.8 has no ``math.nextafter``."""
    if x == y:
        return y
    if x == 0.0:
        return math.copysign(5e-324, y)
    (bits,) = struct.unpack("<q", struct.pack("<d", x))
    return struct.unpack("<d", struct.pack("<q", bits + ((x < y) == (x > 0) or -1)))[0]


@pytest.mark.parametrize("target", TARGETS)
def test_nextafter_steps_by_one_bit_even_when_comparisons_flush_subnormals(
    tmp_path, target
):
    # Cross zero, the word carry, the normal/subnormal boundary and both infinities.
    values = [
        0.0,
        5e-324,
        9e-323,
        float.fromhex("0x0.00000ffffffffp-1022"),
        float.fromhex("0x0.0000100000000p-1022"),
        float.fromhex("0x0.fffffffffffffp-1022"),
        float.fromhex("0x1p-1022"),
        1.0,
        float.fromhex("0x1.fffffffffffffp1023"),
        math.inf,
    ]
    values += [-x for x in values]
    values.append(math.nan)
    pairs = [(x, y) for x in values for y in values]
    source = """
    extern "C" __global__ void step_toward(const double* x, const double* y, double* outp) {
        unsigned i = blockIdx.x;
        outp[i] = nextafter(x[i], y[i]);
    }
    """
    first, second = zip(*pairs)
    buffers = [("d", list(first)), ("d", list(second)), ("d", [9.0] * len(pairs))]
    actual = kernel_values(tmp_path, source, target, buffers, len(pairs), suffix=".cu")[
        2
    ]
    assert len(actual) == len(pairs)
    for (x, y), value in zip(pairs, actual):
        expected = math.nextafter(x, y)
        if math.isnan(expected):
            assert math.isnan(value), (x, y, value)
        else:
            assert value.hex() == expected.hex(), (x, y)
