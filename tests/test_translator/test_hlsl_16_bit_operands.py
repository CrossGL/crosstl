"""HLSL computes ``h * 0.1`` and ``u + 1`` in 16 bits, and says which operand's type an operation has.

The expected values are the ones that DXC's own output gives.
"""

import struct

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.hub_types import KEEPS_NARROW_TYPES, TypeScope
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
# i = -25536, j = -1, lowest = -32768, u = 65534, v = 7, I = 12, U = 9
INTEGERS = [
    ("u + 1", 65535),
    ("u + 2", 0),
    ("u + 2u", 65536),
    ("u - 65535", 65535),
    ("i + u", 39998),
    ("u + I", 65546),
    ("U - j", 10),
    ("u * min(7, v)", 65522),
    ("~(u / (v | 1))", 56173),
    ("~max(u, v)", 1),
    ("max(u, i)", 65534),
    ("max(min(-1, 255), j / (v | 1))", 65535),
    ("(u ^ (i % 5)) - max(u - i, 255 + i)", 25282),
    ("min((-1 > u ? 1 : 0), (2 - (1 + 2)))", -1),
    ("i << 3", -7680),
    ("(-1 + ((1 + 2) % (v | 1)))", 2),
    ("abs(lowest) - 1", 32767),
    ("dot(uint16_t2(u, v), uint16_t2(u, v))", 53),
    ("(i == 40000) + (u < -1) * 2 + (j == 65535) * 4", 7),
    ("(max(k, j) & ((u < I) ? -1 : 2)) < (min(i, i) & -1) ? 1 : 0", 0),
    ("(U < 10 ? u : i) >> 1", 32767),
]
# h = 0.0999755859375, k2 = -1.7001953125
HALVES = [
    ("h * 0.1", 0.0099945068359375),
    ("h * 0.1f", 0.009997558780014515),
    ("h == 0.1 ? 1 : 0", 1.0),
    ("h + 1", 1.099609375),
    ("1.1h", 1.099609375),
    ("g + 1.1h", -0.6005859375),
    ("h * I", 1.19921875),
    ("g + (u >> 3)", 8192.0),
    ("max(h, g) + h * h", 0.1099853515625),
    ("min(1.5, h) + g * g", 2.990234375),
    ("max(abs(h), 3 * u)", float("inf")),
    ("rcp(h) + g", 8.296875),
    ("saturate(h) + g", -1.6005859375),
    ("ldexp(g, 2.0)", -6.80078125),
    ("-0.1f + (v > 9 ? h : g)", -1.800195336341858),
    ("0.7 - g", 2.400390625),
]


def _program():
    lines = [
        f"  o[{k}] = uint(int({text}));" for k, (text, _value) in enumerate(INTEGERS)
    ]
    lines += [
        f"  {{ precise float r = float({text}); o[{k}] = asuint(r); }}"
        for k, (text, _value) in enumerate(HALVES, len(INTEGERS))
    ]
    count = len(INTEGERS) + len(HALVES)
    return "\n".join(
        [
            "RWStructuredBuffer<uint> a : register(u0);",
            "RWStructuredBuffer<uint> o : register(u1);",
            "[numthreads(1, 1, 1)] void main() {",
            "  int16_t i = int16_t(a[0]), j = int16_t(a[1]), k = int16_t(a[2]), lowest = int16_t(a[8]);",
            "  uint16_t u = uint16_t(a[2]), v = uint16_t(a[3]); int I = int(a[4]); uint U = a[5];",
            "  precise float16_t h = asfloat16(uint16_t(a[6])), g = asfloat16(uint16_t(a[7]));",
            *lines,
            f"  uint16_t w = u; w *= 3; o[{count}] = w; w += 65535; o[{count + 1}] = w;",
            f"  precise float16_t x = h; x *= 0.1; o[{count + 2}] = asuint(float(x));",
            "}",
        ]
    )


SOURCE = _program()


def buffers():
    size = len(INTEGERS) + len(HALVES) + 3
    values = [40000, 65535, 65534, 7, 12, 9, 0x2E66, 0xBECD, 0x8000]
    return [("I", values), ("I", [0] * size)]


@pytest.mark.parametrize("target", TARGETS)
def test_operations_have_the_types_of_hlsl(tmp_path, target):
    result = kernel_values(
        tmp_path,
        SOURCE,
        target,
        buffers(),
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )[1]
    integers = struct.unpack(
        f"<{len(INTEGERS)}i",
        struct.pack(f"<{len(INTEGERS)}I", *result[: len(INTEGERS)]),
    )
    floats = struct.unpack(
        f"<{len(HALVES) + 3}f",
        struct.pack(f"<{len(HALVES) + 3}I", *result[len(INTEGERS) :]),
    )
    wrong = {
        text: (found, value)
        for (text, value), found in zip(INTEGERS + HALVES, (*integers, *floats))
        if found != value
    }
    assert not wrong
    # u *= 3; u += 65535; h *= 0.1
    assert result[-3:-1] == [65530, 65529]
    assert floats[-1] == 0.0099945068359375


SAME_AS_HLSL = {
    "u + 1": "u + uint16(1)",
    "u + U": "u + U",
    "h * 0.1": "h * float16(0.1)",
    "h * 0.1f": "float(h) * 0.1",
    "h * f": "h * f",
    "1.5h": "float16(1.5)",
    "u << 2": "u << uint16(2)",
    "i + u": "uint16(i) + u",
    "h + i": "h + float16(i)",
    "f + 1.0": "f + 1.0",
    "I + 1": "I + 1",
}


@pytest.mark.parametrize("text", SAME_AS_HLSL)
def test_only_operands_of_another_type_are_converted(tmp_path, text):
    path = tmp_path / "probe.hlsl"
    path.write_text(
        "RWStructuredBuffer<float> o : register(u0);\n"
        "cbuffer C { float f; int I; uint U; };\n"
        "[numthreads(1, 1, 1)] void main() { int16_t i = int16_t(I); uint16_t u = uint16_t(U);\n"
        f"  float16_t h = float16_t(f); o[0] = float({text}); }}"
    )
    assert f"o[0] = float({SAME_AS_HLSL[text]});" in crosstl.translate(
        str(path), backend="cgl"
    )


def test_halves_without_native_types_are_floats(tmp_path):
    # DXC computes ``half`` in ``float`` unless a program names a 16-bit type.
    path = tmp_path / "probe.hlsl"
    path.write_text(
        "RWStructuredBuffer<float> o : register(u0);\n"
        "[numthreads(1, 1, 1)] void main() { half h = o[1]; o[0] = h * 0.1 + 1.5h; }"
    )
    assert "o[0] = (h * 0.1) + 1.5;" in crosstl.translate(str(path), backend="cgl")
    code = crosstl.translate(
        str(path), backend="cgl", source_options={"enable_16bit_types": True}
    )
    assert "o[0] = (h * float16(0.1)) + float16(1.5);" in code


@pytest.mark.parametrize("keeps, bits", [(True, 16), (False, 32)])
def test_the_shared_inference_knows_which_sources_promote(keeps, bits):
    program = Parser(
        Lexer(
            "shader S { compute { void main() { uint16_t a; uint16_t b; bool c; "
            "x = a + b; x = a << 3; x = max(a, b); x = c ? a : b; x = a * 2; } } }"
        ).tokens
    ).parse()
    program.annotations[KEEPS_NARROW_TYPES] = keeps
    scope = TypeScope(program)
    (stage,) = program.stages.values()
    statements = stage.entry_point.body.statements
    for declaration in statements[:3]:
        scope.declare(declaration.name, declaration.var_type)
    values = [statement.expression.value for statement in statements[3:]]
    # Values of one type keep it in ``?:``, in C++ as well, and ``max`` exists for every integer type.
    assert [scope.infer(value).bits for value in values] == [bits, bits, 16, 16, 32]


def test_min_of_a_wrapped_and_a_plain_number_is_valid_in_glsl_es(tmp_path):
    if not validators.available("glsl"):
        pytest.skip("needs glslangValidator")
    path = tmp_path / "probe.hlsl"
    path.write_text(
        "RWStructuredBuffer<uint> o : register(u0);\n"
        "[numthreads(1, 1, 1)] void main() { uint16_t u = uint16_t(o[1]), v = uint16_t(o[2]);\n"
        "  o[0] = uint(max(u - v, v)); }"
    )
    code = crosstl.translate(str(path), backend="gles")
    verdict = validators.validate("glsl", code, "compute")
    assert verdict.accepted, verdict.log


HALF_FUNCTIONS = """shader S {
    buffer float* o;
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            half a = half(o[0]);
            half b = half(o[1]);
            half2 v = half2(a, b);
            o[2] = float(max(a, b) + a);
            o[3] = float(clamp(a, b, a) * b);
            o[4] = float(inverseSqrt(a) * a);
            o[5] = float(max(v, v.yx).y * b);
            o[6] = float(ldexp(a, 2) + b);
        }
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_arithmetic_on_the_result_of_a_function_of_halves_is_rounded(tmp_path, target):
    values = [1.0, 0.0009765625 / 2 + 2**-20, *[0.0] * 5]
    out = kernel_values(
        tmp_path,
        HALF_FUNCTIONS,
        target,
        [("f", values)],
        1,
        suffix=".cgl",
        dx_layout=target == "directx",
    )[0]
    a, b = 1.0, values[1]

    def half(value):
        return struct.unpack("<e", struct.pack("<e", value))[0]

    b = half(b)
    assert out[2:] == [half(a + a), half(a * b), 1.0, half(a * b), half(4 * a + b)]


CONDITION = """shader S {
    buffer int* a;
    buffer uint* o;
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            int i = a[0];
            int k = a[1];
            uint v = (min(i, k) & -1) < k ? 1 : 0;
            uint w = uint(min(k > 0 ? 1 : 0, 2 - 3));
            o[0] = v;
            o[1] = w;
        }
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_unsigned_result_leaves_a_condition_signed(tmp_path, target):
    out = kernel_values(
        tmp_path,
        CONDITION,
        target,
        [("i", [-25536, 2]), ("I", [9, 9])],
        1,
        suffix=".cgl",
        dx_layout=target == "directx",
    )[1]
    assert out == [1, 0xFFFFFFFF]
