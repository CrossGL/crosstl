"""OpenCL C integer, math and conversion built-ins that the importer writes as CrossGL helpers.

``popcount``, ``clz``, ``ctz``, ``hadd``, ``rhadd`` and ``rotate`` (OpenCL C 3.0 section 6.15.3), ``mul24`` and
``mad24``, ``maxmag``, ``minmag``, ``pown``, ``rootn``, ``logb`` and ``nan`` (section 6.15.2), and the ``convert_``
built-ins to ``long`` and ``ulong`` with ``_sat`` or a rounding mode and to a floating-point type with ``_rtn``,
``_rtp`` or ``_rtz`` (section 6.4.3) had no CrossGL equivalent, so the importer left them undeclared or refused them.
:mod:`crosstl.backend.OpenCL.library_helpers` writes each with CrossGL's portable built-ins. The execution tests run
the Metal that CrossTL writes from each kernel on the system GPU and compare every result with a Python model of the
OpenCL C definition.
"""

import math
import re
import shutil
import struct
import subprocess
from fractions import Fraction

import numpy as np
import pytest

import crosstl
from crosstl.backend.OpenCL.conversions import OpenCLConversionUnsupportedError
from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import OpenCLToCrossGLConverter
from crosstl.backend.OpenCL.OpenCLLexer import OpenCLLexer
from crosstl.backend.OpenCL.OpenCLParser import OpenCLParser
from crosstl.translator.lexer import Lexer as CrossGLLexer
from crosstl.translator.parser import Parser as CrossGLParser

KERNEL = """\
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void k(__global int* a, __global float* f, __global double* d, __global long* l) {{
    uint i = get_global_id(0);
{body}
}}
"""

# OpenCL C type -> (bits, signed, CrossGL type).
INTEGERS = {
    "char": (8, True, "i8"),
    "uchar": (8, False, "u8"),
    "short": (16, True, "i16"),
    "ushort": (16, False, "u16"),
    "int": (32, True, "i32"),
    "uint": (32, False, "u32"),
    "long": (64, True, "i64"),
    "ulong": (64, False, "u64"),
}


def to_crossgl(source):
    ast = OpenCLParser(OpenCLLexer(source).tokenize()).parse()
    crossgl = OpenCLToCrossGLConverter().generate(ast)
    CrossGLParser(CrossGLLexer(crossgl).get_tokens()).parse()
    return crossgl


def kernel_crossgl(body):
    return to_crossgl(KERNEL.format(body=body))


def split(crossgl):
    """``(helpers, kernel)``: the CrossGL before the kernel and the kernel itself."""
    helpers, kernel = crossgl.split("// Kernel: k", 1)
    return re.sub(r"\s+", " ", helpers), re.sub(r"\s+", " ", kernel)


@pytest.mark.parametrize(
    "function", ["popcount", "clz", "ctz", "hadd", "rhadd", "rotate"]
)
@pytest.mark.parametrize("opencl_type", sorted(INTEGERS))
def test_integer_function_calls_a_helper_of_its_type(function, opencl_type):
    crosstype = INTEGERS[opencl_type][2]
    arguments = "x, y" if function in ("hadd", "rhadd", "rotate") else "x"
    crossgl = kernel_crossgl(
        f"    {opencl_type} x = ({opencl_type})a[i];\n    {opencl_type} y = ({opencl_type})a[i + 1];\n"
        f"    {opencl_type} r = {function}({arguments});\n    l[i] = (long)r;"
    )
    helpers, kernel = split(crossgl)
    name = f"cl_{function}_{crosstype}"
    assert f"{crosstype} {name}({crosstype} x" in helpers
    assert f"var r: {crosstype} = {name}({arguments});" in kernel


def test_clz_and_ctz_of_zero_are_the_width_of_the_type():
    helpers, _ = split(
        kernel_crossgl("    uchar x = (uchar)a[i];\n    a[i] = clz(x) + ctz(x);")
    )
    # findMSB and findLSB of zero are -1 (GLSL 4.60 section 8.8).
    assert "return u8(7 - findMSB((u32(x) & 255u)));" in helpers
    assert "return u8(min(u32(findLSB(u32(x))), 8u));" in helpers


def test_64_bit_counts_combine_both_halves():
    helpers, _ = split(
        kernel_crossgl("    l[i] = clz(l[i]) + ctz(l[i]) + popcount(l[i]);")
    )
    assert "return i64(bitCount(u32(x)) + bitCount(u32(x >> 32u)));" in helpers
    assert "return i64(31 - findMSB(high));" in helpers
    assert "return i64(63 - findMSB(u32(x)));" in helpers
    assert "return i64(min(u32(findLSB(u32(x >> 32u))), 32u) + 32u);" in helpers


def test_halving_adds_do_not_overflow_the_sum():
    helpers, _ = split(
        kernel_crossgl("    a[i] = hadd(a[i], a[i + 1]) + rhadd(a[i], a[i + 1]);")
    )
    assert "return i32((x >> 1u) + (y >> 1u) + ((x & y) & i32(1)));" in helpers
    assert "return i32((x >> 1u) + (y >> 1u) + ((x | y) & i32(1)));" in helpers


def test_rotate_takes_the_count_modulo_the_width():
    helpers, _ = split(
        kernel_crossgl(
            "    short x = (short)a[i];\n    a[i] = rotate(x, (short)a[i + 1]);"
        )
    )
    assert "var count: u32 = u32(y) & 15u;" in helpers
    assert "return i16((bits << count) | (bits >> ((16u - count) & 15u)));" in helpers


def test_mul24_and_mad24_are_the_32_bit_product():
    _, kernel = split(
        kernel_crossgl("    a[i] = mul24(a[i], 3) + mad24(a[i], a[i + 1], 7);")
    )
    assert "a[i] = (((a[i]) * (3)) + ((a[i]) * (a[(i + 1)]) + (7)));" in kernel


def test_vector_helper_applies_the_scalar_helper_to_each_component():
    helpers, kernel = split(
        kernel_crossgl(
            "    int3 v = (int3)(a[i], a[i + 1], a[i + 2]);\n    int3 r = popcount(v);\n    a[i] = r.x;"
        )
    )
    assert (
        "vec3<i32> cl_popcount_vec3_i32(vec3<i32> x) { return vec3<i32>(cl_popcount_i32(x.x), "
        "cl_popcount_i32(x.y), cl_popcount_i32(x.z)); }"
    ) in helpers
    assert "cl_popcount_vec3_i32(v)" in kernel


def test_argument_with_a_side_effect_is_evaluated_once():
    helpers, kernel = split(
        kernel_crossgl("    int j = a[i];\n    a[i] = popcount(j++) + j;")
    )
    assert kernel.count("j++") == 1
    assert "a[i] = (cl_popcount_i32((j++)) + j);" in kernel


@pytest.mark.parametrize(
    "call, helper",
    [
        ("rotate(a[i], 3)", "cl_rotate_i32(a[i], 3)"),
        ("popcount(a[i] + 1)", "cl_popcount_i32((a[i] + 1))"),
        ("(int)popcount(l[i] >> 3)", "cl_popcount_i64((l[i] >> 3))"),
    ],
)
def test_literal_and_arithmetic_arguments_take_their_c_types(call, helper):
    _, kernel = split(kernel_crossgl(f"    a[i] = {call};"))
    assert helper in kernel


def test_helpers_are_declared_once_per_type():
    helpers, _ = split(
        kernel_crossgl(
            "    a[i] = popcount(a[i]) + popcount(a[i + 1]);\n    l[i] = popcount(l[i]);"
        )
    )
    assert helpers.count("i32 cl_popcount_i32(i32 x)") == 1
    assert helpers.count("i64 cl_popcount_i64(i64 x)") == 1


def test_a_user_function_with_a_builtin_name_is_called():
    source = (
        "int popcount(int x) { return x + 1; }\n"
        "__kernel void k(__global int* a) { uint i = get_global_id(0); a[i] = popcount(a[i]); }\n"
    )
    crossgl = to_crossgl(source)
    assert "cl_popcount" not in crossgl
    assert "a[i] = popcount(a[i]);" in crossgl


def test_maxmag_compares_magnitudes_and_falls_back_to_fmax():
    helpers, kernel = split(
        kernel_crossgl("    f[i] = maxmag(f[i], f[i + 1]) + minmag(f[i], f[i + 1]);")
    )
    assert (
        "f32 cl_maxmag_f32(f32 x, f32 y) { if (abs(x) > abs(y)) { return x; } if (abs(y) > abs(x)) { return y; } "
        "return fmax(x, y); }"
    ) in helpers
    assert "if (abs(x) < abs(y)) { return x; }" in helpers
    assert (
        "f[i] = (cl_maxmag_f32(f[i], f[(i + 1)]) + cl_minmag_f32(f[i], f[(i + 1)]));"
        in kernel
    )


def test_rootn_and_logb_have_the_section_7_5_1_special_values():
    helpers, _ = split(kernel_crossgl("    f[i] = rootn(f[i], a[i]) + logb(f[i]);"))
    # rootn(x, 0) and rootn of a negative x with an even n are NaNs.
    assert "if (y == 0) { return uintBitsToFloat(0x7FC00000u); }" in helpers
    assert "if (x < f32(0.0)) { return uintBitsToFloat(0x7FC00000u); }" in helpers
    # logb(+-0) is -inf and logb(+-inf) is +inf.
    assert "if (x == f32(0.0)) { return -uintBitsToFloat(0x7F800000u); }" in helpers
    assert "if (isinf(x)) { return abs(x); }" in helpers


def test_double_logb_is_left_to_the_targets_that_refuse_it():
    # CrossGL's ilogb has no double helper, so logb(double) stays the call the generators refuse by name.
    _, kernel = split(kernel_crossgl("    d[i] = logb(d[i]);"))
    assert "d[i] = logb(d[i]);" in kernel


def test_nan_places_the_code_in_the_low_significand_bits():
    helpers, _ = split(kernel_crossgl("    f[i] = nan((uint)a[i]);"))
    assert "return uintBitsToFloat(0x7FC00000u | (x & 0x003FFFFFu));" in helpers


def test_eight_lane_vectors_count_in_halves():
    helpers, kernel = split(
        kernel_crossgl(
            "    int8 v = (int8)(a[i]);\n    int8 r = popcount(v);\n    a[i] = r.s0;"
        )
    )
    assert "cgl_popcount_int8(v)" in kernel and "a[i] = r.lo.x;" in kernel
    assert "cl_popcount_vec4_i32(" in helpers


def test_long_conversion_from_float_rounds_clamps_and_maps_nan_to_zero():
    helpers, kernel = split(kernel_crossgl("    l[i] = convert_long_sat_rtn(f[i]);"))
    assert "l[i] = cl_convert_long_sat_rtn_f32(f[i]);" in kernel
    assert "if (isnan(x)) { return i64(0); }" in helpers
    assert "var rounded: f32 = floor(x);" in helpers
    assert (
        "if (rounded >= f32(9223372036854775808.0)) { return (~(i64(1) << 63u)); }"
        in helpers
    )
    assert (
        "if (rounded < f32(-9223372036854775808.0)) { return (i64(1) << 63u); }"
        in helpers
    )


@pytest.mark.parametrize(
    "call, expected",
    [
        # An integer needs no rounding, and every int fits a long.
        ("convert_long_rtp(a[i])", "l[i] = i64(a[i]);"),
        ("convert_long_sat(a[i])", "l[i] = i64(a[i]);"),
        # Without _sat or a mode the generic conversion applies.
        ("convert_long(f[i])", "l[i] = i64(f[i]);"),
    ],
)
def test_long_conversions_that_need_no_helper(call, expected):
    crossgl = kernel_crossgl(f"    l[i] = {call};")
    assert "cl_convert" not in crossgl
    assert expected in split(crossgl)[1]


def test_saturating_unsigned_conversion_of_a_signed_integer_clamps_at_zero():
    helpers, kernel = split(kernel_crossgl("    l[i] = (long)convert_ulong_sat(a[i]);"))
    assert (
        "u64 cl_convert_ulong_sat_i32(i32 x) { if (x < i32(0)) { return u64(0); } return u64(x); }"
        in helpers
    )


def test_exact_floating_point_conversions_are_constructors():
    _, kernel = split(
        kernel_crossgl(
            "    d[i] = convert_double_rtz(f[i]);\n    f[i] = convert_float_rtn((short)a[i]);"
        )
    )
    assert "d[i] = f64(f[i]);" in kernel
    assert "f[i] = f32(i16(a[i]));" in kernel


def test_directed_float_conversion_steps_one_unit_toward_its_direction():
    helpers, kernel = split(kernel_crossgl("    f[i] = convert_float_rtz(d[i]);"))
    assert "f[i] = cl_convert_float_rtz_f64(d[i]);" in kernel
    assert (
        "var rounded: f32 = f32(x); var back: f64 = f64(rounded); var exact: f64 = x;"
        in helpers
    )
    assert "if (back > exact && exact > f64(0)) {" in helpers
    assert "return uintBitsToFloat(u32(floatBitsToUint(rounded) - u32(1)));" in helpers


def test_directed_conversion_without_an_exact_comparison_type_is_refused():
    # No CrossGL type holds every long and every double exactly, so the rounding cannot be checked.
    with pytest.raises(
        OpenCLConversionUnsupportedError, match="convert_double_rtp rounds"
    ):
        kernel_crossgl("    d[i] = convert_double_rtp(l[i]);")


def test_int_to_float_conversion_compares_in_a_64_bit_integer():
    helpers, _ = split(kernel_crossgl("    f[i] = convert_float_rtp(a[i]);"))
    assert "var back: i64 = i64(rounded); var exact: i64 = i64(x);" in helpers


ALL_FUNCTIONS = """\
    char c = (char)a[i];
    ushort us = (ushort)a[i];
    ulong ul = (ulong)l[i];
    int3 v = (int3)(a[i], a[i + 1], a[i + 2]);
    a[i] = popcount(c) + clz(us) + ctz(a[i]) + hadd(a[i], 3) + rhadd(us, us) + rotate(a[i], 5);
    a[i + 1] = popcount(v).y + rotate(v, (int3)(1)).z + mul24(a[i], 3) + mad24(a[i], 2, 1);
    l[i] = (long)popcount(ul) + clz(l[i]) + rotate(l[i], 9L) + convert_long_sat_rte(f[i]);
    l[i + 1] = (long)convert_ulong_rtn((half)f[i]) + convert_long_sat(ul);
    half h = convert_half_rtz(f[i]) + convert_half_rtp(us);
    f[i] = maxmag(f[i], 2.0f) + minmag(f[i], -1.0f) + pown(f[i], a[i]) + rootn(f[i], 3) + logb(f[i])
        + nan((uint)a[i]) + convert_float_rtn(a[i]) + convert_float_rtz(d[i]) + (float)h;
    d[i] = maxmag(d[i], 1.0) + minmag(d[i], -2.0) + convert_double_rtp(f[i]) + convert_double_rtz(a[i]);
"""


def _translate(tmp_path, backend, body=ALL_FUNCTIONS):
    source = tmp_path / "kernel.cl"
    source.write_text(KERNEL.format(body=body), encoding="utf-8")
    return crosstl.translate(str(source), backend=backend)


def test_translation_compiles_as_hlsl(tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not on PATH")
    code = _translate(tmp_path, "directx")
    (tmp_path / "kernel.hlsl").write_text(code, encoding="utf-8")
    entry = re.findall(r"void\s+(\w+)\s*\(", code)[-1]
    command = [
        dxc,
        "-T",
        "cs_6_6",
        "-E",
        entry,
        "-HV",
        "2021",
        "-enable-16bit-types",
        "kernel.hlsl",
        "-Fo",
        "k.bin",
    ]
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


# --- Execution on the system GPU -------------------------------------------------------------------------------

N = 256
EXECUTION = """\
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void k(__global const uint* a, __global const uint* b, __global uint* o) {{
    uint i = get_global_id(0);
{body}
}}
"""


def _metal_device():
    metal = pytest.importorskip("Metal")
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    return metal, device


def _run(tmp_path, body, inputs, words):
    """Translate the OpenCL C kernel ``body`` to Metal, run ``N`` threads with the word buffers ``inputs`` (``a``
    and ``b``), and return the ``words`` words of ``o``. Metal's safe math mode keeps IEEE 754 semantics.
    """
    metal, device = _metal_device()
    source = tmp_path / "kernel.cl"
    source.write_text(EXECUTION.format(body=body), encoding="utf-8")
    msl = crosstl.translate(str(source), backend="metal")
    options = metal.MTLCompileOptions.new()
    options.setMathMode_(metal.MTLMathModeSafe)
    options.setMathFloatingPointFunctions_(metal.MTLMathFloatingPointFunctionsPrecise)
    library, error = device.newLibraryWithSource_options_error_(msl, options, None)
    assert library is not None, f"{error}\n{msl}"
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_("kernel_k"), None
    )
    assert pipeline is not None, error
    # The translation drops a buffer the kernel does not read, so bind each by its name.
    slots = {
        m[1]: int(m[2])
        for m in re.finditer(r"\*\s*(\w+)\s*\[\[buffer\((\d+)\)\]\]", msl)
    }
    buffers = {}
    for name, values in zip("ab", inputs):
        data = struct.pack(f"<{len(values)}I", *values)
        buffers[name] = device.newBufferWithBytes_length_options_(data, len(data), 0)
    buffers["o"] = device.newBufferWithLength_options_(4 * words, 0)
    commands = device.newCommandQueue().commandBuffer()
    encoder = commands.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    for name, buffer in buffers.items():
        if name in slots:
            encoder.setBuffer_offset_atIndex_(buffer, 0, slots[name])
    encoder.dispatchThreads_threadsPerThreadgroup_(
        metal.MTLSizeMake(N, 1, 1), metal.MTLSizeMake(64, 1, 1)
    )
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    return list(
        struct.unpack(f"<{words}I", buffers["o"].contents().as_buffer(4 * words))
    )


def _wrap(value, bits, signed):
    value &= (1 << bits) - 1
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _integers(bits, signed, seed):
    rng = np.random.default_rng(seed)
    edges = [
        0,
        1,
        2,
        3,
        -1,
        -2,
        (1 << (bits - 1)) - 1,
        -(1 << (bits - 1)),
        1 << (bits - 2),
        7,
        8,
        63,
        64,
    ]
    values = [_wrap(e, bits, signed) for e in edges]
    while len(values) < N:
        width = int(rng.integers(1, bits + 1))
        values.append(
            _wrap(
                int(rng.integers(0, 1 << 62)) * 4 + int(rng.integers(0, 4)),
                width,
                signed and width == bits,
            )
        )
    return [_wrap(v, bits, signed) for v in values]


def _words(values, bits):
    if bits < 64:
        return [v & 0xFFFFFFFF for v in values]
    return [w for v in values for w in ((v & 0xFFFFFFFF), (v >> 32) & 0xFFFFFFFF)]


def _load(opencl_type, buffer, name):
    if INTEGERS[opencl_type][0] == 64:
        return f"{opencl_type} {name} = ({opencl_type})((((ulong){buffer}[2 * i + 1]) << 32) | (ulong){buffer}[2 * i]);"
    return f"{opencl_type} {name} = ({opencl_type}){buffer}[i];"


def _store(opencl_type):
    bits, signed, _ = INTEGERS[opencl_type]
    if bits == 64:
        return "o[2 * i] = (uint)((ulong)r); o[2 * i + 1] = (uint)(((ulong)r) >> 32);"
    return "o[i] = (uint)((int)r);" if signed else "o[i] = (uint)r;"


def _integer_model(function, bits, signed, x, y):
    unsigned = x & ((1 << bits) - 1)
    if function == "popcount":
        return bin(unsigned).count("1")
    if function == "clz":
        return bits - unsigned.bit_length()
    if function == "ctz":
        return bits if unsigned == 0 else (unsigned & -unsigned).bit_length() - 1
    if function == "hadd":
        return (x + y) >> 1
    if function == "rhadd":
        return (x + y + 1) >> 1
    count = y & (bits - 1)
    return (unsigned << count) | (unsigned >> (bits - count))


@pytest.mark.parametrize(
    "function", ["popcount", "clz", "ctz", "hadd", "rhadd", "rotate"]
)
@pytest.mark.parametrize("opencl_type", ["char", "ushort", "int", "ulong"])
def test_integer_functions_compute_the_opencl_values(tmp_path, function, opencl_type):
    bits, signed, _ = INTEGERS[opencl_type]
    xs, ys = _integers(bits, signed, 1), _integers(bits, signed, 2)
    arguments = "x, y" if function in ("hadd", "rhadd", "rotate") else "x"
    body = "\n".join(
        [
            _load(opencl_type, "a", "x"),
            _load(opencl_type, "b", "y"),
            f"{opencl_type} r = {function}({arguments});",
            _store(opencl_type),
        ]
    )
    got = _run(
        tmp_path,
        body,
        [_words(xs, bits), _words(ys, bits)],
        N * (2 if bits == 64 else 1),
    )
    expected = [
        _wrap(_integer_model(function, bits, signed, x, y), bits, signed)
        for x, y in zip(xs, ys)
    ]
    assert got == _words(expected, bits)


def test_mul24_and_mad24_compute_the_opencl_values(tmp_path):
    rng = np.random.default_rng(3)
    xs = [int(v) for v in rng.integers(-(1 << 23), 1 << 23, N)]
    ys = [int(v) for v in rng.integers(-(1 << 23), 1 << 23, N)]
    body = "int x = (int)a[i];\nint y = (int)b[i];\nint r = mul24(x, y) ^ mad24(y, x, x);\no[i] = (uint)r;"
    got = _run(tmp_path, body, [_words(xs, 32), _words(ys, 32)], N)
    assert got == [
        (_wrap(x * y, 32, True) ^ _wrap(x * y + x, 32, True)) & 0xFFFFFFFF
        for x, y in zip(xs, ys)
    ]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _value(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def _floats(seed, dtype):
    """Values of ``dtype`` with the special values first. Apple GPUs flush binary32 subnormals, which OpenCL C allows
    (single-precision denormals are optional, OpenCL C 3.0 section 7.2), so the binary32 values are normal or zero.
    """
    rng = np.random.default_rng(seed)
    special = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -2.5,
        3.0,
        2.0,
        4.0,
        27.0,
        -8.0,
        1e-3,
        -7.25,
        math.inf,
        -math.inf,
        math.nan,
    ]
    special += [1e30, 1.5e-38] if dtype is np.float32 else [60000.0, 6e-8]
    values = special + [
        float(rng.standard_normal() * 10.0 ** int(rng.integers(-3, 4)))
        for _ in range(N)
    ]
    return [float(dtype(v)) for v in values[:N]]


def _close(units, dtype):
    def close(got, expected):
        g, e = _value(got), _value(expected)
        if math.isnan(e):
            return math.isnan(g)
        if math.isinf(e) or e == 0.0 or math.isnan(g) or math.isinf(g):
            return got == expected or (
                dtype is np.float32 and abs(e) < 2.0**-126 and g == 0.0
            )
        if dtype is np.float32 and abs(e) < 2.0**-126:
            return g == 0.0 or abs(g - e) <= units * 2.0**-149
        return abs(g - e) <= units * float(np.spacing(dtype(abs(e))))

    return close


def _pown_model(x, n):
    if n == 0:
        return 1.0
    if math.isnan(x):
        return x
    if x == 0.0 or math.isinf(x):
        edge = math.inf if (x == 0.0) == (n < 0) else 0.0
        return math.copysign(edge, x) if n & 1 else edge
    power = Fraction(x) ** n
    if abs(power) > 2**200:
        return math.copysign(math.inf, x) if n & 1 else math.inf
    return float(power)


def _rootn_model(x, n):
    if n == 0 or math.isnan(x) or (x < 0 and n % 2 == 0):
        return math.nan
    if x == 0.0 or math.isinf(x):
        magnitude = math.inf if (x == 0.0) == (n < 0) else 0.0
        return math.copysign(magnitude, x) if n % 2 else magnitude
    # Double precision is far finer than the binary32 or binary16 tolerance.
    magnitude = abs(x) ** (1.0 / n)
    return math.copysign(magnitude, x) if n % 2 else magnitude


def _logb_model(x):
    if math.isnan(x):
        return x
    if math.isinf(x):
        return math.inf
    if x == 0.0:
        return -math.inf
    return float(math.frexp(abs(x))[1] - 1)


def _magnitude_model(function, x, y):
    larger = abs(x) > abs(y) if function == "maxmag" else abs(x) < abs(y)
    smaller = abs(y) > abs(x) if function == "maxmag" else abs(y) < abs(x)
    if larger:
        return x
    if smaller:
        return y
    if math.isnan(x) or math.isnan(y):
        return y if math.isnan(x) else x
    return (max if function == "maxmag" else min)(x, y)


EXPONENTS = [0, 1, -1, 2, -2, 3, -3, 5, 7, -7, 10, 31, -31, 4, 40, -40]


@pytest.mark.parametrize("function", ["maxmag", "minmag", "pown", "rootn", "logb"])
@pytest.mark.parametrize("opencl_type", ["float", "half"])
def test_math_functions_compute_the_opencl_values(tmp_path, function, opencl_type):
    dtype = np.float32 if opencl_type == "float" else np.float16
    xs, ys = _floats(6, dtype), _floats(7, dtype)
    ns = [EXPONENTS[k % len(EXPONENTS)] for k in range(N)]
    if function in ("pown", "rootn"):
        second, call, values = (
            "int y = (int)b[i];",
            f"{function}(x, y)",
            [n & 0xFFFFFFFF for n in ns],
        )
        model = _pown_model if function == "pown" else _rootn_model
        expected = [model(x, n) for x, n in zip(xs, ns)]
    elif function == "logb":
        second, call, values = "", "logb(x)", [0] * N
        expected = [_logb_model(x) for x in xs]
    else:
        second, call, values = (
            f"{opencl_type} y = ({opencl_type})as_float(b[i]);",
            f"{function}(x, y)",
            [_bits(y) for y in ys],
        )
        expected = [_magnitude_model(function, x, y) for x, y in zip(xs, ys)]
    body = f"{opencl_type} x = ({opencl_type})as_float(a[i]);\n{second}\n{opencl_type} r = {call};\no[i] = as_uint((float)r);"
    got = _run(tmp_path, body, [[_bits(x) for x in xs], values], N)
    with np.errstate(over="ignore"):
        expected_words = [_bits(float(dtype(e))) for e in expected]
    # OpenCL C 3.0 section 7.4: pown and rootn within 4 ulp in binary32 and 2 in binary16; the others are exact.
    units = (4 if dtype is np.float32 else 2) if function in ("pown", "rootn") else 0
    close = _close(units, dtype)
    bad = [
        (x, _value(g), _value(e))
        for x, g, e in zip(xs, got, expected_words)
        if not close(g, e)
    ]
    if function in ("maxmag", "minmag"):
        # fmax(+0, -0) may return either zero.
        bad = [(x, g, e) for x, g, e in bad if not (g == 0.0 and e == 0.0)]
    assert not bad, bad[:5]


def test_nan_is_a_quiet_nan_of_each_width(tmp_path):
    body = "float x = nan(a[i]);\nhalf h = nan((ushort)a[i]);\no[i] = (isnan(x) && isnan(h)) ? 1u : 0u;"
    assert _run(tmp_path, body, [list(range(N))], N) == [1] * N


def _directed(exact, dtype, mode):
    """The value of ``dtype`` that the exact rational ``exact`` converts to in the rounding ``mode``."""
    nearest = dtype(float(exact))
    if not math.isinf(float(nearest)) and Fraction(float(nearest)) == exact:
        return nearest
    above = (
        float(nearest) > 0
        if math.isinf(float(nearest))
        else Fraction(float(nearest)) > exact
    )
    if mode == "rtz":
        mode = "rtn" if exact > 0 else "rtp"
    if mode == "rtn" and above:
        return np.nextafter(nearest, dtype(-np.inf), dtype=dtype)
    if mode == "rtp" and not above:
        return np.nextafter(nearest, dtype(np.inf), dtype=dtype)
    return nearest


@pytest.mark.parametrize(
    "conversion, source",
    [
        ("convert_long_rte", "float"),
        ("convert_long_sat_rtn", "float"),
        ("convert_long_sat_rtp", "half"),
        ("convert_ulong_rtn", "float"),
        ("convert_ulong_sat_rtz", "float"),
        ("convert_ulong_sat_rte", "half"),
    ],
)
def test_long_conversions_of_floats_compute_the_opencl_values(
    tmp_path, conversion, source
):
    dtype = np.float32 if source == "float" else np.float16
    edges = (
        [9.3e18, -9.3e18, 1.9e19, 9.2233715e18, 1.8446743e19]
        if source == "float"
        else [65504.0, -65504.0]
    )
    xs = [
        float(dtype(v)) for v in edges + [-1.0, 2.5, -2.5, 3.5, 0.49, -0.51]
    ] + _floats(8, dtype)
    xs = xs[:N]
    unsigned = "ulong" in conversion
    low, high = (0, 2**64 - 1) if unsigned else (-(2**63), 2**63 - 1)
    mode = conversion.rsplit("_", 1)[1]
    destination = "ulong" if unsigned else "long"
    body = f"{source} x = ({source})as_float(a[i]);\n{destination} r = {conversion}(x);\n{_store(destination)}"
    got = _run(tmp_path, body, [[_bits(x) for x in xs]], 2 * N)
    expected = []
    for x in xs:
        if math.isnan(x):
            expected.append(0)
            continue
        if math.isinf(x):
            expected.append(high if x > 0 else low)
            continue
        exact = Fraction(x)
        rounded = {
            "rte": round(exact),
            "rtn": math.floor(exact),
            "rtp": math.ceil(exact),
            "rtz": int(exact),
        }[mode]
        expected.append(min(max(rounded, low), high))
    assert got == _words(expected, 64)


@pytest.mark.parametrize("source", ["char", "int", "long", "ulong"])
def test_saturating_long_conversions_of_integers_clamp(tmp_path, source):
    bits, signed, _ = INTEGERS[source]
    xs = _integers(bits, signed, 9)
    body = f"{_load(source, 'a', 'x')}\nlong s = convert_long_sat(x);\nulong u = convert_ulong_sat(x);\nlong r = s ^ (long)u;\n{_store('long')}"
    got = _run(tmp_path, body, [_words(xs, bits)], 2 * N)
    expected = [
        _wrap(min(max(x, -(2**63)), 2**63 - 1) ^ min(max(x, 0), 2**64 - 1), 64, True)
        for x in xs
    ]
    assert got == _words(expected, 64)


@pytest.mark.parametrize("mode", ["rtn", "rtp", "rtz"])
@pytest.mark.parametrize("source", ["int", "uint", "short", "ushort", "float"])
def test_directed_floating_point_conversions_compute_the_opencl_values(
    tmp_path, mode, source
):
    destination, dtype = (
        ("float", np.float32) if source in ("int", "uint") else ("half", np.float16)
    )
    if source == "float":
        xs = [70000.0, -70000.0, 65519.0, 65520.0, 1e-8, -1e-8, 3e-5, 6.1e-5] + _floats(
            10, np.float32
        )
        xs = [float(np.float32(x)) for x in xs[:N]]
        load, values = "float x = as_float(a[i]);", [_bits(x) for x in xs]
    else:
        bits, signed, _ = INTEGERS[source]
        xs = _integers(bits, signed, 11)
        load, values = _load(source, "a", "x"), _words(xs, bits)
    body = f"{load}\n{destination} r = convert_{destination}_{mode}(x);\no[i] = as_uint((float)r);"
    got = _run(tmp_path, body, [values], N)
    with np.errstate(over="ignore"):
        expected = [
            (
                _bits(float(dtype(x)))
                if isinstance(x, float) and (math.isnan(x) or math.isinf(x) or x == 0.0)
                else _bits(float(_directed(Fraction(x), dtype, mode)))
            )
            for x in xs
        ]
    bad = [
        (x, _value(g), _value(e))
        for x, g, e in zip(xs, got, expected)
        if g != e and not (math.isnan(_value(g)) and math.isnan(_value(e)))
    ]
    assert not bad, bad[:5]
