"""Binary64 exponential, logarithmic, trigonometric, inverse trigonometric, hyperbolic and rounding functions on
targets whose built-ins take binary32 at most.

The OpenGL, Vulkan, DirectX, Slang and Rust outputs call the CrossGL helpers of
crosstl/translator/semantics/libm_binary64 instead of the built-ins, which have no binary64 form there; targets with
binary64 math libraries keep the call. The helpers' accuracy and special values are measured on their CrossGL text by tests/conformance/libm64_accuracy.py.
"""

import math
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from crosstl.translator.semantics import Binary64MathError
from crosstl.translator.semantics.libm_binary64 import FUNCTIONS
from tests.conformance import libm64_accuracy
from tools.coverage import validators

TARGETS = ("opengl", "vulkan", "directx", "slang", "rust")

CUDA = """extern "C" __global__ void probe(const double* a, const double* b, double* o) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    o[i] = exp(a[i]) + exp2(a[i]) + log(b[i]) + log2(b[i]) + pow(a[i], b[i]);
    o[i] += asin(a[i]) + acos(a[i]) + atan(a[i]) + atan2(a[i], b[i]) + round(b[i]);
    o[i] += sinh(a[i]) + cosh(a[i]) + tanh(a[i]) + asinh(a[i]) + acosh(b[i]) + atanh(a[i]);
    double s, c;
    sincos(b[i], &s, &c);
    o[i] += sin(a[i]) + cos(a[i]) + tan(a[i]) + s + c;
    o[i] += erf(a[i]) + erfc(a[i]) + log10(b[i]) + cbrt(a[i]) + hypot(a[i], b[i]);
}
"""

CROSSGL = """@compute
@workgroup_size(64, 1, 1)
fn probe(
    @group(0) @binding(0) var<storage, read_write> data: array<f64>,
    @group(0) @binding(1) var<storage, read_write> values: array<f32>
) {
    var i: u32 = gl_GlobalInvocationID.x;
    var x: f64 = data[i];
    BODY
}
"""


def translate(tmp_path, source, backend, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def crossgl(tmp_path, body, backend):
    return translate(tmp_path, CROSSGL.replace("BODY", body), backend, ".cgl")


def _bits(values):
    return np.asarray(values, np.float64).view(np.uint64)


# Accuracy -------------------------------------------------------------------------------------------------------
# The largest error each helper may have on its samples, in ulps. CUDA bounds its binary64 functions (CUDA C++
# Programming Guide, mathematical functions appendix) at one ulp for exp, exp2, log, log2, cosh and tanh, two for
# pow, sinh, asin, acos, atan, atan2 and atanh, and three for asinh and acosh, and rounds exactly; CUDA is the
# strictest of the languages whose programs call these functions on double values. The bounds below are that bound
# or one ulp, whichever is smaller. CUDA bounds erf at two, erfc at five, log10 at two, cbrt at one and hypot at two.
BOUNDS = {
    "erfc": 3.0,
    "log10": 2.0,
    "atan2": 2.0,
    "atanh": 2.0,
    "asinh": 3.0,
    "acosh": 3.0,
}
EXACT = {
    "__cgl_round_away",
    "floor",
    "ceil",
    "trunc",
    "round",
    "roundEven",
    "rint",
}


@pytest.mark.parametrize("function", sorted(libm64_accuracy.HELPERS))
def test_each_helper_is_within_its_bound_on_its_samples(function):
    # The samples cover every exponent, the reduction boundaries and subnormal results.
    operands = libm64_accuracy.samples(function, count=400)
    worst, where = libm64_accuracy.max_error(function, *operands)
    if function in EXACT:
        assert worst == 0.0, (function, worst, where)
    else:
        assert worst < BOUNDS.get(function, 1.0), (function, worst, where)


def test_hyperbolic_helpers_round_once():
    # sinh, cosh and tanh carry e^x as a double-double (libm_binary64/extended.py) and round once at the end, so
    # they stay near half an ulp, including near the overflow threshold where e^x itself overflows.
    for function in ("sinh", "cosh", "tanh"):
        operands = libm64_accuracy.samples(function, count=400)
        worst, where = libm64_accuracy.max_error(function, *operands)
        assert worst < 0.6, (function, worst, where)


def test_erfc_rounds_to_positive_zero_at_the_first_underflow_input():
    # Adjacent binary64 inputs bracket half the smallest subnormal.
    first_zero = 0x403B39DC41E48BFD
    words = [first_zero - 1, first_zero, first_zero + 1]
    x = np.array(words, np.uint64).view(np.float64)
    reference = [float(libm64_accuracy.reference("erfc", float(v))) for v in x]
    assert _bits(reference).tolist() == [1, 0, 0]
    assert _bits(libm64_accuracy.evaluate("erfc", x)).tolist() == [1, 0, 0]
    assert (
        _bits(libm64_accuracy.evaluate("erfc", -x)).tolist()
        == _bits([2.0] * 3).tolist()
    )


def test_exact_cases_are_exact():
    integers = np.arange(-1074, 1024, dtype=np.float64)
    assert np.array_equal(
        _bits(libm64_accuracy.evaluate("exp2", integers)),
        _bits(np.ldexp(1.0, integers.astype(int))),
    )
    powers = np.ldexp(1.0, np.arange(-1074, 1024))
    assert np.array_equal(
        libm64_accuracy.evaluate("log2", powers),
        np.arange(-1074, 1024, dtype=np.float64),
    )
    x = np.array([3.0, -2.0, 10.0, 2.0, 7.0, -3.0, 0.5])
    y = np.array([5.0, 3.0, 22.0, -1074.0, 3.0, 4.0, -3.0])
    want = np.array([243.0, -8.0, 1e22, 2.0**-1074, 343.0, 81.0, 8.0])
    assert np.array_equal(libm64_accuracy.evaluate("pow", x, y), want)
    assert np.array_equal(libm64_accuracy.evaluate("exp", [0.0, -0.0]), [1.0, 1.0])
    decades = np.arange(-300, 300, dtype=np.float64)
    tens = [float(f"1e{int(decade)}") for decade in decades]
    assert np.array_equal(libm64_accuracy.evaluate("log10", tens), decades)
    cubes = np.arange(-50.0, 50.0)
    assert np.array_equal(libm64_accuracy.evaluate("cbrt", cubes**3), cubes)


INF, NAN = math.inf, math.nan

_ROUNDED = [
    (NAN, NAN),
    (INF, INF),
    (-INF, -INF),
    (0.0, 0.0),
    (-0.0, -0.0),
    (4503599627370497.0, 4503599627370497.0),
    (-1e300, -1e300),
]
_LOGARITHM = [
    (NAN, NAN),
    (INF, INF),
    (0.0, -INF),
    (-0.0, -INF),
    (-1.0, NAN),
    (1.0, 0.0),
]

UNARY_SPECIAL_VALUES = {
    "floor": [*_ROUNDED, (0.5, 0.0), (-0.5, -1.0), (2.5, 2.0), (-1e-300, -1.0)],
    "ceil": [*_ROUNDED, (0.5, 1.0), (-0.5, -0.0), (2.5, 3.0), (1e-300, 1.0)],
    "trunc": [
        *_ROUNDED,
        (0.5, 0.0),
        (-0.5, -0.0),
        (-2.5, -2.0),
        (1048575.75, 1048575.0),
    ],
    "roundEven": [
        *_ROUNDED,
        (0.5, 0.0),
        (-0.5, -0.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (-1.5, -2.0),
    ],
    "sqrt": [(NAN, NAN), (INF, INF), (-1.0, NAN), (0.0, 0.0), (-0.0, -0.0), (4.0, 2.0)],
    "cbrt": [
        (NAN, NAN),
        (INF, INF),
        (-INF, -INF),
        (0.0, 0.0),
        (-0.0, -0.0),
        (-8.0, -2.0),
    ],
    "log10": _LOGARITHM,
    "erf": [(NAN, NAN), (INF, 1.0), (-INF, -1.0), (0.0, 0.0), (-0.0, -0.0), (7.0, 1.0)],
    "erfc": [(NAN, NAN), (INF, 0.0), (-INF, 2.0), (0.0, 1.0), (28.0, 0.0), (-7.0, 2.0)],
    "exp": [
        (NAN, NAN),
        (INF, INF),
        (-INF, 0.0),
        (710.0, INF),
        (-746.0, 0.0),
        (1e-300, 1.0),
    ],
    "exp2": [
        (NAN, NAN),
        (INF, INF),
        (-INF, 0.0),
        (1024.0, INF),
        (-1075.0, 0.0),
        (-1074.0, 2.0**-1074),
    ],
    "log": [
        (NAN, NAN),
        (0.0, -INF),
        (-0.0, -INF),
        (-1.0, NAN),
        (-INF, NAN),
        (INF, INF),
        (1.0, 0.0),
    ],
    "log2": [
        (NAN, NAN),
        (0.0, -INF),
        (-0.0, -INF),
        (-1.0, NAN),
        (-INF, NAN),
        (INF, INF),
        (1.0, 0.0),
    ],
    # C99 Annex F.9.1 and F.9.2.
    "asin": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (1.0, math.pi / 2),
        (-1.0, -math.pi / 2),
        (1.0 + 2.0**-52, NAN),
        (-2.0, NAN),
        (INF, NAN),
    ],
    "acos": [
        (NAN, NAN),
        (1.0, 0.0),
        (-1.0, math.pi),
        (0.0, math.pi / 2),
        (-0.0, math.pi / 2),
        (1.0 + 2.0**-52, NAN),
        (-INF, NAN),
    ],
    "atan": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, math.pi / 2),
        (-INF, -math.pi / 2),
        (2.0**70, math.pi / 2),
    ],
    "sinh": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, INF),
        (-INF, -INF),
        (711.0, INF),
        (-711.0, -INF),
        (2.0**-1074, 2.0**-1074),
    ],
    "cosh": [
        (NAN, NAN),
        (0.0, 1.0),
        (-0.0, 1.0),
        (INF, INF),
        (-INF, INF),
        (711.0, INF),
        (-711.0, INF),
    ],
    "tanh": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, 1.0),
        (-INF, -1.0),
        (30.0, 1.0),
        (-30.0, -1.0),
        (-(2.0**-1074), -(2.0**-1074)),
    ],
    "asinh": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, INF),
        (-INF, -INF),
    ],
    "acosh": [
        (NAN, NAN),
        (1.0, 0.0),
        (1.0 - 2.0**-53, NAN),
        (0.0, NAN),
        (-INF, NAN),
        (INF, INF),
    ],
    # C99 F.9.1.5-7: sin and tan keep the sign of a zero, cos(+-0) = 1, and infinities give NaN.
    "sin": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, NAN),
        (-INF, NAN),
        (2.0**-1074, 2.0**-1074),
        (-(2.0**-1074), -(2.0**-1074)),
    ],
    "cos": [
        (NAN, NAN),
        (0.0, 1.0),
        (-0.0, 1.0),
        (INF, NAN),
        (-INF, NAN),
        (2.0**-1074, 1.0),
    ],
    "tan": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (INF, NAN),
        (-INF, NAN),
        (-(2.0**-1074), -(2.0**-1074)),
    ],
    "atanh": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (1.0, INF),
        (-1.0, -INF),
        (1.0 + 2.0**-52, NAN),
        (-INF, NAN),
    ],
    # C11 7.12.9.6: halfway cases away from zero, the sign of a zero kept.
    "__cgl_round_away": [
        (NAN, NAN),
        (0.0, 0.0),
        (-0.0, -0.0),
        (0.49999999999999994, 0.0),
        (-0.49999999999999994, -0.0),
        (0.5, 1.0),
        (-0.5, -1.0),
        (2.5, 3.0),
        (-2.5, -3.0),
        (1048575.5, 1048576.0),
        (4503599627370495.5, 4503599627370496.0),
        (4503599627370497.0, 4503599627370497.0),
        (INF, INF),
        (-INF, -INF),
        (2.0**-1074, 0.0),
    ],
}


@pytest.mark.parametrize("function", sorted(UNARY_SPECIAL_VALUES))
def test_unary_special_values_follow_c99_annex_f(function):
    cases = UNARY_SPECIAL_VALUES[function]
    got = libm64_accuracy.evaluate(function, [operand for operand, _ in cases])
    for (operand, want), result in zip(cases, got):
        if math.isnan(want):
            assert math.isnan(result), (function, operand, result)
        else:
            # Bit equality: the sign of a zero result is part of the value.
            assert _bits(result) == _bits(want), (function, operand, result, want)


def test_hypot_special_values_follow_c99_annex_f():
    cases = [
        (INF, NAN),
        (NAN, -INF),
        (NAN, 1.0),
        (0.0, -0.0),
        (-3.0, 4.0),
        (1e300, 1e300),
    ]
    got = libm64_accuracy.evaluate("hypot", *zip(*cases))
    assert np.isnan(got[2]) and not np.isnan(got[[0, 1, 3, 4, 5]]).any()
    assert list(got[[0, 1, 3, 4]]) == [INF, INF, 0.0, 5.0]
    assert got[5] == math.hypot(1e300, 1e300)


# C99 Annex F.9.4.4, which CUDA and HIP follow.
POW_SPECIAL_VALUES = [
    (0.0, -3.0, INF),
    (-0.0, -3.0, -INF),
    (0.0, -2.0, INF),
    (-0.0, -2.5, INF),
    (-0.0, 3.0, -0.0),
    (0.0, 3.0, 0.0),
    (-0.0, 2.5, 0.0),
    (-0.0, -INF, INF),
    (-1.0, INF, 1.0),
    (-1.0, -INF, 1.0),
    (1.0, NAN, 1.0),
    (1.0, -INF, 1.0),
    (NAN, 0.0, 1.0),
    (NAN, -0.0, 1.0),
    (-2.0, 0.5, NAN),
    (-1.0, 0.5, NAN),
    (0.5, -INF, INF),
    (2.0, -INF, 0.0),
    (0.5, INF, 0.0),
    (2.0, INF, INF),
    (-INF, -3.0, -0.0),
    (-INF, -2.0, 0.0),
    (-INF, 3.0, -INF),
    (-INF, 2.0, INF),
    (INF, -0.5, 0.0),
    (INF, 0.5, INF),
    (NAN, 2.0, NAN),
    (2.0, NAN, NAN),
    (10.0, 400.0, INF),
    (-10.0, 401.0, -INF),
    (10.0, -400.0, 0.0),
    (-10.0, -401.0, -0.0),
    (1.0 - 2.0**-53, 2.0**70, 0.0),
    (1.0 + 2.0**-52, 2.0**70, INF),
    (-2.0, 2.0**60 + 1.0, INF),
]


# C99 Annex F.9.1.4.
ATAN2_SPECIAL_VALUES = [
    (0.0, -0.0, math.pi),
    (-0.0, -0.0, -math.pi),
    (0.0, 0.0, 0.0),
    (-0.0, 0.0, -0.0),
    (0.0, -1.0, math.pi),
    (-0.0, -1.0, -math.pi),
    (0.0, 1.0, 0.0),
    (-0.0, 1.0, -0.0),
    (-1.0, 0.0, -math.pi / 2),
    (-1.0, -0.0, -math.pi / 2),
    (1.0, 0.0, math.pi / 2),
    (1.0, -0.0, math.pi / 2),
    (1.0, -INF, math.pi),
    (-1.0, -INF, -math.pi),
    (1.0, INF, 0.0),
    (-1.0, INF, -0.0),
    (INF, 1.0, math.pi / 2),
    (-INF, 1.0, -math.pi / 2),
    (INF, -INF, 3 * math.pi / 4),
    (-INF, -INF, -3 * math.pi / 4),
    (INF, INF, math.pi / 4),
    (-INF, INF, -math.pi / 4),
    (NAN, 1.0, NAN),
    (1.0, NAN, NAN),
]


def test_atan2_special_values_follow_c99_annex_f():
    y = [case[0] for case in ATAN2_SPECIAL_VALUES]
    x = [case[1] for case in ATAN2_SPECIAL_VALUES]
    got = libm64_accuracy.evaluate("atan2", y, x)
    for (ordinate, abscissa, want), result in zip(ATAN2_SPECIAL_VALUES, got):
        if math.isnan(want):
            assert math.isnan(result), (ordinate, abscissa, result)
        else:
            assert _bits(result) == _bits(want), (ordinate, abscissa, result, want)


def test_pow_special_values_follow_c99_annex_f():
    x = [case[0] for case in POW_SPECIAL_VALUES]
    y = [case[1] for case in POW_SPECIAL_VALUES]
    got = libm64_accuracy.evaluate("pow", x, y)
    for (base, exponent, want), result in zip(POW_SPECIAL_VALUES, got):
        if math.isnan(want):
            assert math.isnan(result), (base, exponent, result)
        else:
            assert _bits(result) == _bits(want), (base, exponent, result, want)


def test_the_evaluator_refuses_a_literal_binary32_cannot_hold():
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader T {\n double f(double x) { return x * 0.1; }\n}\n"
    )
    evaluator = libm64_accuracy.Evaluator(program.functions)
    with pytest.raises(libm64_accuracy.Unmodelled, match="not exact in binary32"):
        evaluator.call("f", [np.array([1.0])], np.ones(1, bool))


# Translation ----------------------------------------------------------------------------------------------------
def _calls(text, name):
    import re

    return re.findall(rf"(?<![\w.]){name}\s*\(", text)


def test_erfc_shares_the_tail_between_positive_and_negative_inputs():
    from crosstl.translator.semantics.libm_binary64 import helper_program_source

    source = helper_program_source([FUNCTIONS["erfc"][0]])
    # One definition and one call, including after either saturation branch.
    assert len(_calls(source, "cgl_rule_libm64_erfc_tail")) == 2


@pytest.mark.parametrize("backend", ["opengl", "directx", "slang", "rust"])
def test_cuda_binary64_math_calls_the_helpers(tmp_path, backend):
    code = translate(tmp_path, CUDA, backend, ".cu")
    for function, (helper, _) in FUNCTIONS.items():
        assert _calls(code, helper), (function, backend)
        assert not _calls(code, function), (function, backend)
    assert "Sun Microsystems" in code


def test_cuda_binary64_math_is_valid_spirv(tmp_path):
    code = translate(tmp_path, CUDA, "vulkan", ".cu")
    for name in (
        "Exp",
        "Exp2",
        "Log",
        "Log2",
        "Pow",
        "Asin",
        "Acos",
        "Atan",
        "Atan2",
        "Sinh",
        "Cosh",
        "Tanh",
        "Asinh",
        "Acosh",
        "Atanh",
        "Round",
        "Sin",
        "Cos",
        "Tan",
    ):
        assert f"%1 {name} " not in code
    assert "PackDouble2x32" in code and "UnpackDouble2x32" in code
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        source = tmp_path / "out.spvasm"
        source.write_text(code, encoding="utf-8")
        subprocess.run(
            ["spirv-as", str(source), "-o", str(tmp_path / "out.spv")], check=True
        )
        subprocess.run(["spirv-val", str(tmp_path / "out.spv")], check=True)


@pytest.mark.skipif(
    shutil.which("glslangValidator") is None, reason="glslangValidator is not installed"
)
def test_cuda_binary64_math_compiles_with_glslang(tmp_path):
    code = translate(tmp_path, CUDA, "opengl", ".cu")
    shader = tmp_path / "out.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["glslangValidator", "-V", str(shader), "-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-2000:]


@pytest.mark.parametrize("language", ["slang", "rust"])
def test_cuda_binary64_math_compiles_with_slangc_and_rust_gpu(tmp_path, language):
    # Both write the built-ins as GLSL.std.450 instructions, which take no binary64 operand.
    if not validators.available(language):
        pytest.skip(f"the {language} compiler is not installed")
    code = translate(tmp_path, CUDA, language, ".cu")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log


def test_trigonometric_tables_are_pi():
    # The 24-bit chunks of 2/pi and of pi/2 the reductions use, recomputed from pi to 1700 bits.
    from crosstl.translator.semantics.libm_binary64 import trig

    bits = libm64_accuracy._PI_BITS
    pi = libm64_accuracy.pi_scaled()
    count = len(trig.TWO_OVER_PI)
    two_over_pi = (1 << (bits + 1 + 24 * count)) // pi
    assert list(trig.TWO_OVER_PI) == [
        (two_over_pi >> (24 * (count - 1 - index))) & 0xFFFFFF for index in range(count)
    ]
    for index, words in enumerate(trig.PIO2_CHUNKS):
        scale = 23 + 24 * index
        chunk = ((pi << scale) >> (bits + 1)) & 0xFFFFFF
        assert words == _words(chunk * 2.0**-scale)


def _words(value):
    raw = int(np.float64(value).view(np.uint64))
    return (raw >> 32, raw & 0xFFFFFFFF)


def test_every_block_of_two_over_pi_round_trips():
    from crosstl.translator.semantics.libm_binary64 import trig

    words = np.asarray((0, 0, *trig.TWO_OVER_PI), dtype=np.uint32)
    blocks = np.arange(len(words) // 4, dtype=np.int32)
    lanes = libm64_accuracy.evaluator().call(
        trig._TWO_OVER_PI_CHUNK, [blocks], np.ones(blocks.shape, bool)
    )
    np.testing.assert_array_equal(np.column_stack(lanes).reshape(-1), words)


def test_trigonometric_reduction_uses_integer_chunk_indices(tmp_path):
    code = crossgl(tmp_path, "data[i] = sin(x) + cos(x);", "vulkan")
    assert "OpUDiv" in code and "OpFDiv" not in code

    # e0 is the unbiased exponent minus 23. Probe both sides of the
    # initial e0 > 3 guard and every 24-bit step through the 2/pi table.
    boundaries = np.ldexp(1.0, [27, *range(50, 1024, 24)])
    values = libm64_accuracy._neighbours(boundaries, count=1)
    operands = np.concatenate([values, -values])
    for function in ("sin", "cos", "tan"):
        worst, where = libm64_accuracy.max_error(function, operands)
        assert worst < 1.0, (function, worst, where)


def test_bessel_waves_share_the_phase_but_reduce_the_double_angle_separately(tmp_path):
    source = """__global__ void k(double* x, double* r) {
        r[0] = j0(x[0]);
        r[1] = y1(x[1]);
    }"""
    code = translate(tmp_path, source, "opengl", ".cu")
    # The two orders share a single reduction per phase. cos(2*x) is still
    # needed to recover the small difference near a zero of either wave.
    assert code.count("cgl_rule_builtin_bessel_phase(x)") == 2
    assert code.count("cgl_rule_libm64_rem_pio2(x)") == 2
    assert "cgl_rule_libm64_sin(" not in code
    assert code.count("cgl_rule_libm64_cos(") >= 2
    assert code.count("x + x") >= 2


def test_trigonometric_reduction_keeps_the_hardest_cancellations():
    # Operands within 2^-58 of a multiple of pi/2, where the reduction cancels the most leading bits, including the
    # closest binary64 one; the medium-size reduction's second and third parts of pi/2, and the Payne-Hanek one.
    operands = np.concatenate(
        [
            libm64_accuracy._near_multiples_of_half_pi(range(-52, 972, 3)),
            [6381956970095103 * 2.0**797],
        ]
    )
    for function in ("sin", "cos", "tan"):
        worst, where = libm64_accuracy.max_error(function, operands)
        assert worst < 1.0, (function, worst, where)


@pytest.mark.parametrize("backend", ["opengl", "directx", "slang", "rust"])
def test_trigonometric_lifts_and_libm_spellings_call_the_helpers(tmp_path, backend):
    body = (
        "var v: vec2<f64> = vec2<f64>(x, x * 3.0);\n"
        "    var w: vec2<f64> = sin(v) + cos(v) + tan(v);\n"
        "    data[i] = w.x + w.y + tan(x);"
    )
    code = crossgl(tmp_path, body, backend)
    for name in ("sin_v2", "cos_v2", "tan_v2", "tan"):
        assert _calls(code, f"cgl_rule_libm64_{name}"), (name, backend)
    assert (
        not _calls(code, "sin") and not _calls(code, "cos") and not _calls(code, "tan")
    )


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_targets_with_binary64_math_keep_the_built_ins(tmp_path, backend):
    code = translate(tmp_path, CUDA, backend, ".cu")
    assert "cgl_rule_libm64" not in code
    assert _calls(code, "exp") and _calls(code, "pow")


@pytest.mark.parametrize("backend", TARGETS)
def test_binary32_math_keeps_the_built_ins(tmp_path, backend):
    code = crossgl(
        tmp_path, "values[i] = exp(values[i]) + pow(values[i], 2.0);", backend
    )
    assert "cgl_rule_libm64" not in code


@pytest.mark.parametrize("backend", ["opengl", "directx", "slang", "rust"])
def test_vector_operands_call_a_per_component_lift(tmp_path, backend):
    body = (
        "var v: vec3<f64> = vec3<f64>(x, x + 1.0, x + 2.0);\n"
        "    var w: vec3<f64> = log(v) + pow(v, x);\n"
        "    data[i] = w.x + w.y + w.z;"
    )
    code = crossgl(tmp_path, body, backend)
    assert _calls(code, "cgl_rule_libm64_log_v3")
    assert _calls(code, "cgl_rule_libm64_pow_v3")
    assert not _calls(code, "log") and not _calls(code, "pow")


@pytest.mark.parametrize("backend", ["opengl", "directx", "slang", "rust"])
def test_two_operand_atan_is_atan2(tmp_path, backend):
    # GLSL's atan(y, x) is the two-argument arc tangent (GLSL 4.60 section 8.1).
    code = crossgl(tmp_path, "data[i] = atan(x, x + 1.0) + atan(x);", backend)
    assert _calls(code, "cgl_rule_libm64_atan2") and _calls(
        code, "cgl_rule_libm64_atan"
    )
    assert not _calls(code, "atan") and not _calls(code, "atan2")


@pytest.mark.parametrize("backend", ["opengl", "vulkan"])
def test_mixed_operands_convert_to_binary64(tmp_path, backend):
    body = "data[i] = pow(x, values[i]) + pow(x, 3) + pow(2.0, x);"
    code = crossgl(tmp_path, body, backend)
    if backend == "opengl":
        assert "cgl_rule_libm64_pow(x, double(values[i]))" in code
        assert "cgl_rule_libm64_pow(x, 3)" in code
        # A floating literal in a double context is a double constant (glsl_double_literals).
        assert "cgl_rule_libm64_pow(2.0lf, x)" in code
        assert not _calls(code, "pow")
        return
    assert "%1 Pow " not in code
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        source = tmp_path / "out.spvasm"
        source.write_text(code, encoding="utf-8")
        subprocess.run(
            ["spirv-as", str(source), "-o", str(tmp_path / "out.spv")], check=True
        )
        subprocess.run(["spirv-val", str(tmp_path / "out.spv")], check=True)


def test_a_program_function_named_like_the_built_in_keeps_its_calls(tmp_path):
    source = "fn exp(v: f64) -> f64 {\n    return v + 1.0;\n}\n" + CROSSGL.replace(
        "BODY", "data[i] = exp(x);"
    )
    code = translate(tmp_path, source, "opengl", ".cgl")
    assert "cgl_rule_libm64" not in code


def test_a_program_function_with_a_reserved_name_is_refused(tmp_path):
    source = (
        "fn cgl_rule_libm64_exp(v: f64) -> f64 {\n    return v;\n}\n"
        + CROSSGL.replace("BODY", "data[i] = exp(x) + cgl_rule_libm64_exp(x);")
    )
    with pytest.raises(
        Binary64MathError, match="reserved for the binary64 math helpers"
    ):
        translate(tmp_path, source, "opengl", ".cgl")
