"""Built-in functions a target lacks are defined as CrossGL helper functions.

``tests/conformance/cases/builtin_definitions`` executes the definitions; these tests pin the rewriting.
"""

import math
import re
import struct

import pytest

import crosstl
from crosstl.translator.semantics import builtin_definitions
from crosstl.translator.semantics.builtin_definitions import (
    MISSING,
    PREFIX,
    BuiltinDefinitionError,
)
from crosstl.translator.semantics.hub_types import is_pure_callee
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BITS = """
uint r; uint s; int g; int h;
u[2] = bitfieldExtract(p, 3, 9) + bitfieldInsert(p, q, i, 4) + uaddCarry(p, q, r) + r + usubBorrow(p, q, r) + r;
umulExtended(p, q, r, s);
imulExtended(i, i, g, h);
u[3] = r + s + uint(g + h);
"""
PACKS = """
u[2] = packHalf2x16(a.xy) + packSnorm2x16(a.xy) + packUnorm2x16(a.xy) + packSnorm4x8(a) + packUnorm4x8(a);
f[2] = vec4(unpackHalf2x16(p) + unpackSnorm2x16(p) + unpackUnorm2x16(p), 0.0, 1.0) + unpackSnorm4x8(p)
    + unpackUnorm4x8(p);
"""
COMMON = """
f[2] = degrees(a) + radians(b) + rcp(a) + smoothstep(0.0, 1.0, b) + sign(a) + mad(a, b, a) + faceforward(a, b, a);
vec4 w; f[3] = modf(a, w) + w;
f[4] = vec4(distance(a, b));
"""


def program(body, resources=""):
    return f"""
shader Definitions {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<vec4> f @binding(0);
        RWStructuredBuffer<uint> u @binding(1);
        {resources}
        void main() {{
            vec4 a = f[0];
            vec4 b = f[1];
            uint p = u[0];
            uint q = u[1];
            int i = int(p);
            {body}
        }}
    }}
}}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "definitions.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "mojo", "opencl", "rust", "slang", "wgsl"]
)
@pytest.mark.parametrize("body", [BITS, PACKS, COMMON], ids=["bits", "packs", "common"])
def test_calls_translate(tmp_path, target, body):
    generated = translate(tmp_path, program(body), target)
    called = set(re.findall(r"\b([a-z]\w+)\s*\(", body))
    lacking = {name for name in MISSING[target] if "." not in name}
    for name in called & lacking:
        assert not re.search(rf"(?<!\w){name}\s*\(", generated), name


@pytest.mark.parametrize("target", ["opengl", "directx", "metal", "vulkan", "wgsl"])
def test_the_other_targets_get_no_definition(tmp_path, target):
    generated = translate(tmp_path, program("u[2] = bitfieldExtract(p, 3, 9);"), target)
    assert PREFIX not in generated


@pytest.mark.parametrize(
    "target",
    ["opengl", "directx", "metal", "cuda", "hip", "opencl", "wgsl", "slang", "rust"],
)
def test_scalb_defines_the_floating_exponent_operation_per_component(tmp_path, target):
    generated = translate(tmp_path, program("f[2] = scalb(a, b);"), target)
    assert f"{PREFIX}scalb_f32_v4" in generated
    assert not re.search(r"\bscalb\(", generated)


@pytest.mark.parametrize(
    "target",
    ["opengl", "directx", "metal", "cuda", "hip", "opencl", "wgsl", "slang", "rust"],
)
def test_divmod_shares_the_same_pair_computation_per_component(tmp_path, target):
    body = "f[2] = divmodQuotient(a, b) + divmodRemainder(a, b);"
    generated = translate(tmp_path, program(body), target)
    assert f"{PREFIX}divmod_pair" in generated
    for name in ("divmodQuotient", "divmodRemainder"):
        assert f"{PREFIX}{name}_f32_v4" in generated
        assert not re.search(rf"\b{name}\(", generated)


def test_a_user_function_wins_over_a_divmod_projection(tmp_path):
    own = "float divmodQuotient(float a, float b) { return a + b; }"
    body = "f[2] = vec4(divmodQuotient(a.x, b.x));"
    generated = translate(tmp_path, program(body, own), "opengl")
    assert "divmodQuotient(" in generated
    assert f"{PREFIX}divmod" not in generated


def test_mojo_defines_vector_relations(tmp_path):
    body = "if (any(lessThan(a, b)) && !all(equal(a, b))) { f[2] = mix(a, b, not(greaterThan(a, b))); }"
    generated = translate(tmp_path, program(body), "mojo")
    for name in ("lessThan_f32_v4", "equal_f32_v4", "not_b1_v4", "mix_b_f32_v4"):
        assert f"{PREFIX}{name}(" in generated
    # Mojo reduces a mask itself.
    assert ").reduce_or()" in generated and ").reduce_and()" in generated


def test_a_local_without_a_type_has_the_type_of_its_value(tmp_path):
    body = "let x = bitfieldExtract(p, 3, 9); u[2] = bitfieldInsert(p, x, 4, 4);"
    generated = translate(tmp_path, program(body), "cuda")
    assert f"{PREFIX}bitfieldInsert_u32(" in generated


@pytest.mark.parametrize("target", ["rust", "opencl", "cuda"])
@pytest.mark.parametrize("use", ["", "bits[0] = p; x[0] = bits[1];"])
def test_a_resource_may_have_the_name_of_a_helper_variable(tmp_path, target, use):
    resources = """
        RWStructuredBuffer<uint> bits @binding(2);
        RWStructuredBuffer<uint> x @binding(3);
    """
    source = program(f"u[2] = uint(findMSB(p)); {use}", resources)
    assert f"{PREFIX}findMSB_u32" in translate(tmp_path, source, target) or (
        target == "cuda"
    )


def test_a_program_function_of_the_same_name_is_called(tmp_path):
    source = program("f[2] = degrees(a);").replace(
        "compute {",
        "vec4 degrees(vec4 x) { return x * 2.0; }\n    compute {",
        1,
    )
    assert PREFIX not in translate(tmp_path, source, "cuda")


def test_a_reserved_name_is_refused(tmp_path):
    helper = f"{PREFIX}degrees_f32"
    source = program(f"f[2] = degrees(a) * {helper}(1.0);").replace(
        "compute {", f"float {helper}(float x) {{ return x; }}\n    compute {{", 1
    )
    with pytest.raises(BuiltinDefinitionError, match="reserved"):
        translate(tmp_path, source, "cuda")


def test_helpers_that_write_a_parameter_are_not_pure():
    for name, (
        _kinds,
        _result,
        parameters,
        _body,
    ) in builtin_definitions._COMPONENTS.items():
        helper, _ = builtin_definitions._component_definitions(
            name,
            builtin_definitions.HubType(
                *{"b": ("b", 1), "n": ("u", 16), "w": ("u", 64)}.get(
                    _kinds[0], (_kinds[0], 32)
                )
            ),
        )
        assert is_pure_callee(helper) == ("out " not in parameters), name


SPECIAL = """
f[2] = cbrt(a) + expm1(b) + log1p(a) + erf(a) + erfc(b) + lgamma(a) + tgamma(b) + hypot(a, b) + remainder(a, b);
f[3] = tanpi(a) + sinpi(b) + cospi(a) + vec4(hypot(a.x, 2)) + asinpi(a) + acospi(b) + atanpi(a) + atan2pi(a, b);
"""


@pytest.mark.parametrize(
    "target",
    ["directx", "metal", "opengl", "rust", "slang", "vulkan", "wgsl"],
)
def test_special_functions_are_defined(tmp_path, target):
    generated = translate(tmp_path, program(SPECIAL), target)
    if target != "vulkan":
        for name in ("cbrt", "expm1", "log1p", "erf", "erfc", "tgamma", "remainder"):
            assert re.search(rf"{PREFIX}{name}_f32\w*\(", generated), name
            assert not re.search(rf"(?<!\w){name}\s*\(", generated), name
    if target in ("directx", "opengl", "slang"):
        # The error bounds rest on the order of the operations.
        assert "precise float" in generated


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo", "opencl"])
def test_special_functions_of_a_target_are_kept(tmp_path, target):
    generated = translate(tmp_path, program(SPECIAL), target)
    for name in ("cbrt", "expm1", "log1p", "erf", "erfc", "lgamma", "hypot"):
        assert f"{PREFIX}{name}" not in generated
    assert (f"{PREFIX}tanpi_f32" in generated) == (target != "opencl")


def test_a_shared_helper_precedes_the_functions_that_call_it(tmp_path):
    generated = translate(tmp_path, program("f[2] = erfc(a);"), "metal")
    order = [
        generated.index(f"{PREFIX}{name}(")
        for name in ("exponential", "erfc_tail", "erfc_f32", "erfc_f32_v4")
    ]
    assert order == sorted(order)


def test_lgamma_is_defined_in_the_precision_of_its_operand(tmp_path):
    source = program("double d = double(a.x); f[2].x = float(lgamma(d));")
    assert f"double {PREFIX}lgamma" in translate(tmp_path, source, "opengl")
    single = translate(tmp_path, program("f[2].x = lgamma(a.x);"), "opengl")
    assert f"float {PREFIX}lgamma" in single
    assert "double" not in single


def _binary32_results(tmp_path, target, expression, inputs, count):
    source = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = EXPRESSION;
        }
    }
}
""".replace("EXPRESSION", expression)
    guard = 0x13579BDF
    buffers = [("I", inputs), ("I", [guard] * (count + 1))]
    before, words = kernel_values(tmp_path, source, target, buffers, count, ".cgl")
    assert list(before) == inputs and words[-1] == guard
    return words[:-1]


def _float(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_cube_root_keeps_small_halley_corrections(tmp_path, target):
    # The correction can be subnormal even for normal operands. Check both sides of every
    # exponent transition, including the two thresholds where the helper rescales the input.
    magnitudes = [0, 1, 0x111, 0x00900000, 0x7F7FFFFF, 0x7F800000, 0x7FC00042]
    for exponent in range(1, 255):
        edge = exponent << 23
        magnitudes.extend((edge - 1, edge, edge + 1))
    inputs = [x | sign for x in magnitudes for sign in (0, 0x80000000)]
    words = _binary32_results(tmp_path, target, "cbrt(fin[i])", inputs, len(inputs))
    for word, result in zip(inputs, words):
        x = _float(word)
        if math.isnan(x):
            assert math.isnan(_float(result))
        elif x == 0.0 or math.isinf(x):
            assert result == word
        else:
            root = math.copysign(abs(x) ** (1 / 3), x)
            expected = _bits(root)
            assert abs(int(result) - expected) <= 2, hex(word)


def _binary32_pairs(tmp_path, target, function, magnitudes):
    signed = [x | sign for x in magnitudes for sign in (0, 0x80000000)]
    pairs = [(x, y) for x in signed for y in signed]
    inputs = [word for pair in pairs for word in pair]
    results = _binary32_results(
        tmp_path,
        target,
        f"{function}(fin[2u * i], fin[2u * i + 1u])",
        inputs,
        len(pairs),
    )
    return zip(pairs, results)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_hypot_keeps_tiny_operands_and_outputs(tmp_path, target):
    # Both argument orders, including the 3-4-5 triple in units of the smallest
    # subnormal and values across each boundary where the operands are scaled.
    magnitudes = [
        0,
        1,
        2,
        3,
        4,
        5,
        0x00400001,
        0x00900000,
        0x3F800000,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC00042,
    ]
    # A smaller operand below 2^-63 has a subnormal square. It can still contribute
    # many bits to the norm of a larger operand above 2^-62.
    for boundary in (
        0x00800000,
        0x01000000,
        0x20000000,
        0x20800000,
        0x27800000,
        0x5E800000,
    ):
        magnitudes.extend((boundary - 1, boundary, boundary + 1))
    legs = {_float(3), _float(4)}
    for (a, b), result in _binary32_pairs(tmp_path, target, "hypot", magnitudes):
        x, y = _float(a), _float(b)
        expected = math.hypot(x, y)
        if math.isnan(expected):
            assert math.isnan(_float(result))
        elif expected >= 2**128 - 2**103:
            assert result == 0x7F800000
        elif x == 0 or y == 0 or {abs(x), abs(y)} == legs:
            assert result == _bits(expected)
        else:
            assert result != 0 and abs(int(result) - _bits(expected)) <= 2, (
                hex(a),
                hex(b),
            )


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atan2pi_preserves_direction_at_small_and_large_scales(tmp_path, target):
    # Include signed axes, unequal subnormal coordinates, and both sides of
    # the exponent cutoff for ratios small enough to use atan(r) = r.
    # 0x31AAC957 over 0x7BE0125C rounds to zero only after dividing by pi.
    magnitudes = [
        0,
        1,
        2,
        3,
        5,
        0x00400001,
        0x007FFFFF,
        0x00800000,
        0x00800001,
        0x01000000,
        0x31AAC957,
        0x32FFFFFF,
        0x33000000,
        0x337FFFFF,
        0x33800000,
        0x33800001,
        0x3F800000,
        0x7BE0125C,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC00042,
    ]
    for (a, b), result in _binary32_pairs(tmp_path, target, "atan2pi", magnitudes):
        y, x = _float(a), _float(b)
        angle = math.atan2(y, x) / math.pi
        expected = _bits(angle)
        if math.isnan(angle):
            assert math.isnan(_float(result))
        elif (
            expected & 0x7FFFFFFF == 0
            or x == 0
            or y == 0
            or math.isinf(x)
            or math.isinf(y)
            or abs(x) == abs(y)
        ):
            assert result == expected, (hex(a), hex(b))
        else:
            assert abs(int(result) - expected) <= 3, (hex(a), hex(b))
