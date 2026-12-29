"""Metal's integer arithmetic keeps its values in every target.

Metal computes as C does: numbers narrower than 32 bits and bools become ``int``, and operands of two types take a
common one. The expected values of the written cases come from clang, those of the pairs of types from the rules.
"""

import operator
import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_SIGNATURE = (
    "kernel void k(device const int* a [[buffer(0)]], device int* o [[buffer(1)]])"
)
_VALUES = """
  int v = a[5 * row]; char s = a[5 * row + 1]; uint u = a[5 * row + 2]; uchar w = a[5 * row + 3];
  bool c = a[5 * row + 4] != 0; short h = v; ushort q = v;
"""
_INPUTS = (
    (-1000, -100, 7, 0, 1),
    (70000, 127, -294967296, 201, 0),
)

# Name -> functions, statements and the values left in ``o`` for each of the inputs.
_CASES = {
    # Both arms take the type of a sum of them before the result is computed with or stored.
    "conditional_expressions": (
        """
uchar half_of(int v, bool c) { return (c ? 1 : v) / 2; } int shifted(long x) { return int(x >> 8); }
int scaled(float x) { return int(x / 1024.0f); } short either(bool b, char s, uchar w) { return b ? s : w; }
""",
        """
  uchar x = (c ? 1 : v) / 3; o[i++] = x; x = (c ? s + 1 : v) >> 1; o[i++] = x; x = 0; x += (c ? 1 : v) / 3;
  o[i++] = x; long l = c ? 1u : v; o[i++] = int(l >> 32); l = (c ? -1 : v) * 4096; o[i++] = int(l >> 32);
  float f = c ? 1u : v; o[i++] = f > 0; f = c ? -1 : u; o[i++] = int(f / 1024.0f); o[i++] = half_of(v, c);
  o[i++] = shifted(c ? v : u); o[i++] = scaled(c ? -1 : u); o[i++] = either(c, s, w);
  o[i++] = (c ? s : w) / 2; o[i++] = (c ? v : u) / 2; o[i++] = (c ? h : q) * 1000 / 7;
  o[i++] = (c ? s : true) * -3; o[i++] = (c ? s : 3u) / 2; o[i++] = (c ? 3u : h) / 3;
  o[i++] = (c ? h : u) <= -5; o[i++] = (c ? 4 : u) - 7 < 0; uint z = (c ? 300 : 500) / (v | 1);
  o[i++] = int(z); z = (c ? 300 : 500) / (c ? -3 : -7); o[i++] = int(z); ulong y = c ? u : -5;
  o[i++] = int(y); o[i++] = int(y >> 32);
""",
        [
            [
                0,
                206,
                0,
                0,
                -1,
                1,
                4194304,
                0,
                16777212,
                4194304,
                -100,
                -50,
                2147483148,
                -142857,
                300,
                2147483598,
                1,
                1,
                0,
                0,
                -100,
                7,
                0,
            ],
            [
                37,
                184,
                37,
                0,
                0,
                1,
                3906250,
                184,
                15625000,
                3906250,
                201,
                100,
                2000000000,
                637714,
                -3,
                1,
                1488,
                1,
                0,
                0,
                -71,
                -5,
                0,
            ],
        ],
    ),
    # A constant keeps its own type beside a 16-bit or an unsigned number.
    "constants_beside_narrow_values": (
        "",
        """
  o[i++] = (c ? h : 100000) / 2; o[i++] = (c ? 100000 : h) / 2; o[i++] = (c ? 70000 : q) / 2;
  o[i++] = (c ? ~70000 : h) / 2; o[i++] = (c ? true : 100000) / 2; int x = c ? h : 100000; o[i++] = x;
  x = c ? -70000 : h; o[i++] = x; uint y = c ? h : 100000; o[i++] = int(y); long l = c ? 100000 : h;
  o[i++] = int(l); float f = c ? h : 100000; o[i++] = int(f); o[i++] = u + ~200; o[i++] = c ? ~200 : u;
  o[i++] = ~65536 > u; o[i++] = u & ~7; o[i++] = u + -(3 + 7); o[i++] = u + ~-7;
  uint t[2] = {uint(~4), uint(-4)}; o[i++] = int(t[0] + t[1]); o[i++] = int(max(u, uint(~9)));
""",
        [
            [
                -500,
                50000,
                35000,
                -35000,
                0,
                -1000,
                -70000,
                -1000,
                100000,
                -1000,
                -194,
                -201,
                1,
                0,
                -3,
                13,
                -9,
                -10,
            ],
            [
                50000,
                2232,
                2232,
                2232,
                50000,
                100000,
                4464,
                100000,
                4464,
                100000,
                -294967497,
                -294967296,
                1,
                -294967296,
                -294967306,
                -294967290,
                -9,
                -10,
            ],
        ],
    ),
    # A bool beside a number, and one that ``-``, ``~`` or a compound assignment computes with, is an int.
    "bool_operands": (
        """
bool given(bool p) { return p; } bool flipped(bool p) { char q = ~p; return q; }
bool order(bool b, ushort v, short s) { return (b ? (v != 0) : v) <= s; }
""",
        """
  bool b = u > 7; o[i++] = b + c; o[i++] = b << 3; o[i++] = -b / 2; o[i++] = (-b) >> 1; o[i++] = ~b;
  o[i++] = ~(b == c); o[i++] = -(b + c); float f = -c; o[i++] = int(f * 4); f = ~b; o[i++] = int(f * 4);
  o[i++] = b == 5; o[i++] = c < u; o[i++] = v <= b; o[i++] = c != w; o[i++] = c == 1; o[i++] = b * v;
  o[i++] = v >> c; o[i++] = c | s; o[i++] = (b & c) < v; o[i++] = -c < v; o[i++] = (c ? s : b) - 5 < 0;
  bool d = b + c - 1; o[i++] = d; d = -c; o[i++] = d; o[i++] = flipped(c); o[i++] = order(c, q, h);
  uchar x = -(v <= 3); o[i++] = x; x = -(!u); o[i++] = x; o[i++] = -given(c) - 1; d = c; d ^= v; o[i++] = d;
  d = c; d &= v; o[i++] = d; d = c; d >>= w & 3; o[i++] = d;
""",
        [
            [
                1,
                0,
                0,
                0,
                -1,
                -1,
                -1,
                -4,
                -4,
                0,
                1,
                1,
                1,
                1,
                0,
                -500,
                -99,
                0,
                0,
                1,
                0,
                1,
                1,
                0,
                255,
                0,
                -2,
                1,
                0,
                1,
            ],
            [
                1,
                8,
                0,
                -1,
                -2,
                -1,
                -1,
                0,
                -8,
                0,
                1,
                0,
                1,
                0,
                70000,
                70000,
                127,
                1,
                1,
                1,
                0,
                0,
                1,
                1,
                0,
                0,
                -1,
                1,
                0,
                0,
            ],
        ],
    ),
    # ``x op= y`` computes in the common type of both and then converts to the type of ``x``.
    "compound_assignments": (
        "",
        """
  int n = w | 1; ushort x = q; x /= n; o[i++] = x; x = q; x %= n; o[i++] = x; x = q; x /= -1; o[i++] = x;
  x = 7; x %= -4; o[i++] = x; x = q; x /= h | 1; o[i++] = x; short z = h; z /= 3u; o[i++] = z; z = h; z %= 7u;
  o[i++] = z; z = h; z >>= 3u; o[i++] = z; z = h; z >>= 20; o[i++] = z; z = h; z <<= 16; o[i++] = z; x = q;
  x >>= (w & 31) + 16 & 31; o[i++] = x; x = q; x <<= v & 31; o[i++] = x; x = q; x -= 70000; o[i++] = x;
  uchar y = w; y /= -1; o[i++] = y; y = 9; y /= s; o[i++] = y; char t = s; t /= 3u; o[i++] = t; t = s;
  t %= q | 1; o[i++] = t; uint e = v; e /= n; o[i++] = int(e); int g = v; g %= 7u; o[i++] = g; long l = v;
  l += c ? 1 + u : -5; o[i++] = int(l); o[i++] = int(l >> 32);
""",
        [
            [
                64536,
                0,
                1000,
                3,
                65472,
                21512,
                5,
                -125,
                -1,
                0,
                0,
                0,
                60072,
                0,
                0,
                52,
                -100,
                -1000,
                5,
                -992,
                -1,
            ],
            [
                22,
                42,
                61072,
                3,
                0,
                1488,
                5,
                558,
                0,
                0,
                0,
                0,
                0,
                55,
                0,
                42,
                127,
                348,
                0,
                69995,
                1,
            ],
        ],
    ),
    # Arguments convert to the parameter's type, and a called function may change its own variables or others.
    "calls": (
        """
short sum(short p, int q) { return p + q; } bool above(int p, bool q) { return p > 5 != q; }
uint next(thread uint& seed) { seed = seed * 1664525u + 1013904223u; return seed >> 16; }
int summed(int x) { int r = x; for (int i = 0; i < 3; i++) { r += i * x; } return r; }
struct Total { long sum; ushort small[2]; };
""",
        """
  o[i++] = sum(3u, 4u); o[i++] = sum(u, u); int x = sum(3u, 7u) + 1; o[i++] = x;
  o[i++] = (sum(3u, u) + 3u) >> 1; bool b = sum(3u, 8u); o[i++] = b; o[i++] = above(4294967295u / (w | 1), v);
  o[i++] = above(4294967295u, 3); uint seed = u; long l = s; ulong m = 3; Total t; t.sum = 5; t.small[0] = 7;
  t.small[1] = 9; int j = c; l += next(seed); l -= summed(v); m *= next(seed); m ^= summed(s);
  o[i++] = int(l); o[i++] = int(l >> 32); o[i++] = int(m); o[i++] = int(m >> 32); t.sum += next(seed);
  t.sum -= summed(3); t.small[1] += next(seed); t.small[j] ^= summed(s); t.small[j] <<= next(seed) & 7;
  o[i++] = int(t.sum); o[i++] = int(t.sum >> 32); o[i++] = t.small[0]; o[i++] = t.small[1]; long r[2];
  r[0] = 1; r[1] = 2; r[j] += next(seed); r[1 - j] -= summed(v); o[i++] = int(r[0]); o[i++] = int(r[1]);
  o[i++] = int(r[1] >> 32);
""",
        [
            [
                7,
                14,
                11,
                6,
                1,
                1,
                1,
                19548,
                0,
                -179202,
                -1,
                40133,
                0,
                7,
                9806,
                4001,
                56086,
                0,
            ],
            [
                7,
                20480,
                11,
                5123,
                1,
                0,
                1,
                -217970,
                -1,
                182971,
                0,
                11700,
                0,
                507,
                20171,
                63407,
                -279998,
                -1,
            ],
        ],
    ),
    # A component of a vector is a number of its own type.
    "vector_components": (
        "",
        """
  int4 x; x.x = v; x.y = 5; x.z = -7; x.w = 9; short4 y; y.x = h; y.y = 5; y.z = -7; y.w = 9; uchar4 z;
  z.x = w; z.y = 5; z.z = 200; z.w = 9; int j = c; x[j] *= h; x[j] *= u; x[j] -= s; x[j] /= (q | 1);
  x[j + 1] *= c; x[j] += c ? h : u; x[j + 1] /= c ? 3u : h; y[j] *= h; y[j] += u; y[j] ^= s; y[j] /= (h | 1);
  y[j + 1] *= c ? 1.5f : h; z[j] *= s; z[j] -= u; z[j] /= uchar(w | 1);
  for (int n = 0; n < 4; n++) { o[i++] = x[n]; o[i++] = y[n]; o[i++] = z[n]; } o[i++] = 100 % -z.y;
  o[i++] = z[1] - 300; o[i++] = -y.x / 7 < 0; o[i++] = (z.y - z.z) >> 1; uchar t = -z.y / 5; o[i++] = t;
  o[i++] = ~z.b;
""",
        [
            [
                -1000,
                -1000,
                0,
                -1000,
                -5,
                5,
                1431655763,
                -10,
                200,
                9,
                9,
                9,
                0,
                -295,
                0,
                -98,
                255,
                -201,
            ],
            [
                -294855863,
                3,
                0,
                0,
                22320,
                5,
                -7,
                -7,
                200,
                9,
                9,
                9,
                0,
                -295,
                0,
                -98,
                255,
                -201,
            ],
        ],
    ),
    # ``(a < b) < c >> (d)`` is no call of a template.
    "nested_comparisons": (
        "",
        """
  int m = s, n = w; o[i++] = ((m < m) < ((-1) + n)) ? 3 : 4; o[i++] = ((m < v) < n) ? 3 : 4;
  o[i++] = (m < v && n > (v + 2)) ? 3 : 4; o[i++] = m < v || n < m >> (3); o[i++] = (m < m) < v >> (n & 3);
  o[i++] = m < v ? n < m >> (3) : 4; o[i++] = m < (n < m >> (3)); o[i++] = (m < v & n) > (3);
  o[i++] = (m < v | n) >> (3); int x = (((m < m) < ((-1) + n)) ? v : (u / (v | 1))) >> (n & 3); o[i++] = x;
""",
        [
            [4, 4, 4, 0, 0, 4, 1, 0, 0, 0],
            [3, 3, 4, 1, 1, 0, 0, 0, 25, 35000],
        ],
    ),
    # A case runs on into the next one, over constants and declarations of its own.
    "falling_through_cases": (
        """
int three(int x) { int r = 0; switch (x & 3) { case 0: { int t = 2; r += t; } case 1: { int t = 3; r *= t; } case 2: r += 5; break; default: r = 9; } return r; }
int many(int x) { int r = 1;
switch (x & 7) { case 5: r = 2; default: r += 5; case 1: case 2: { int q = r; r = q * 3; if (r > 4) break; r = 1; } case 3: return r + 1; case 4: r = 7; }
return r; }
""",
        """
  for (int n = 0; n < 8; n++) { o[i++] = three(n + v); o[i++] = many(n); }
""",
        [
            [11, 18, 5, 2, 5, 2, 9, 2, 11, 7, 5, 21, 5, 18, 9, 18],
            [11, 18, 5, 2, 5, 2, 9, 2, 11, 7, 5, 21, 5, 18, 9, 18],
        ],
    ),
    # Constants keep the types and the unsigned order that C gives them.
    "constant_wide_numbers": (
        """
constant ulong LIMIT = ~0ul; constant ulong BIG = 0xf000000000000000ul;
bool larger(ulong a, ulong b) { return a > b; }
""",
        """
  const ulong m = ~0ul; ulong n = ~0ul; ulong zero = 0; o[i++] = m > 5; o[i++] = n > 5; o[i++] = n > zero;
  o[i++] = LIMIT > 5; o[i++] = BIG > LIMIT; o[i++] = BIG > ulong(w); o[i++] = larger(BIG, 7);
  o[i++] = (-1) <= 65535ul; o[i++] = -1 < 5u; o[i++] = -5 / 3u; o[i++] = int((-5 / 3ul) >> 32);
  o[i++] = (-5 > 65535ul) ? 3 : 4; o[i++] = -1l < 5u; o[i++] = -1l < 5ul; o[i++] = u < -5l;
  o[i++] = int(u / -5l); o[i++] = (c ? -1 : -2) < 5ul; o[i++] = 65535ul >= -1; o[i++] = (5ul - 6) > 3;
  o[i++] = (5 - 6) > 3ul; o[i++] = int((BIG / 3) >> 32); long r = (c ? c : n) / 3; o[i++] = int(r);
  o[i++] = int(r >> 32); r = (c ? h : BIG) >> 60; o[i++] = int(r);
""",
        [
            [
                1,
                1,
                1,
                1,
                0,
                1,
                1,
                0,
                0,
                1431655763,
                1431655765,
                3,
                1,
                0,
                0,
                -1,
                0,
                0,
                1,
                1,
                1342177280,
                0,
                0,
                15,
            ],
            [
                1,
                1,
                1,
                1,
                0,
                1,
                1,
                0,
                0,
                1431655763,
                1431655765,
                3,
                1,
                0,
                0,
                -800000000,
                0,
                0,
                1,
                1,
                1342177280,
                1431655765,
                1431655765,
                15,
            ],
        ],
    ),
}


def _kernel(statements, functions=""):
    return f"{_HEADER}{functions}{_SIGNATURE} {{{statements}}}\n"


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", _CASES)
def test_integer_expressions_have_the_values_of_metal(tmp_path, name, target):
    functions, statements, expected = _CASES[name]
    rows = f"int i = 0; for (int row = 0; row < {len(_INPUTS)}; row++) {{"
    source = _kernel(f"{rows}{_VALUES}{statements}}}", functions)
    wanted = [value for values in expected for value in values]
    buffers = [
        ("i", [value for values in _INPUTS for value in values]),
        ("i", [0] * len(wanted)),
    ]
    assert kernel_values(tmp_path, source, target, buffers, 1)[1] == wanted


# Bits and sign of each type.
_TYPES = {
    "bool": (1, False),
    "char": (8, True),
    "uchar": (8, False),
    "short": (16, True),
    "ushort": (16, False),
    "int": (32, True),
    "uint": (32, False),
    "long": (64, True),
    "ulong": (64, False),
}
_OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": lambda x, y: (abs(x) // abs(y)) * (-1 if (x < 0) != (y < 0) else 1),
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "%": lambda x, y: abs(x) % abs(y) * (-1 if x < 0 else 1),
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_OPERANDS = ((-100, -3), (100, 5), (-1, 7), (65535, -1), (7, -300))


def _convert(value, name):
    bits, signed = _TYPES[name]
    if name == "bool":
        return int(value != 0)
    value &= (1 << bits) - 1
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _common(left, right):
    """The type that C computes ``left + right`` in."""
    (left_bits, left_signed), (right_bits, right_signed) = (
        _TYPES[name] if _TYPES[name][0] >= 32 else _TYPES["int"]
        for name in (left, right)
    )
    bits = max(left_bits, right_bits)
    signed = all(
        is_signed or width < bits
        for width, is_signed in ((left_bits, left_signed), (right_bits, right_signed))
    )
    return next(name for name, shape in _TYPES.items() if shape == (bits, signed))


def _computed(symbol, x, left, y, right):
    common = _common(left, right)
    value = _OPERATIONS[symbol](_convert(x, common), _convert(y, common))
    return _convert(int(value), common)


def _written_pairs():
    """Statements and their results: each form with nine pairs of types that name every type on both sides."""
    names = list(_TYPES)
    forms = [
        *((symbol, "binary") for symbol in _OPERATIONS),
        *((symbol, "compound") for symbol in "+-*/&|^%"),
        *(("?:", form) for form in ("first", "second", "divided", "stored")),
    ]
    statements, results = [], []
    for number, (symbol, form) in enumerate(forms):
        for position, left in enumerate(names):
            right = names[(position * 2 + number) % len(names)]
            x, y = f"x_{left}", f"y_{right}"
            if form == "binary":
                written = f"long r = {x} {symbol} {y};"
            elif form == "compound":
                written = f"{left} z = {x}; z {symbol}= {y}; long r = z;"
            elif form == "stored":
                written = f"{right} z = (b ? {x} : {y}) / 3; long r = z;"
            else:
                tail = " / 3" if form == "divided" else ""
                written = (
                    f"long r = ({'b' if form == 'first' else '!b'} ? {x} : {y}){tail};"
                )
            statements.append(
                f"{{ {written} o[n++] = int(r); o[n++] = int(r >> 32); }}"
            )
            results.append((symbol, form, left, right))
    return statements, results


def _pair_value(result, x, y, chosen):
    symbol, form, left, right = result
    x, y = _convert(x, left), _convert(y, right)
    if form in ("binary", "compound"):
        value = _computed(symbol, x, left, y, right)
        return _convert(value, left) if form == "compound" else value
    if form in ("second", "divided"):
        chosen = not chosen
    common = left if left == right else _common(left, right)
    value = _convert(x if chosen else y, common)
    if form in ("divided", "stored"):
        value = _computed("/", value, common, 3, "int")
    return _convert(value, right) if form == "stored" else value


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_pairs_of_integer_types_compute_in_their_common_type(tmp_path, target):
    statements, results = _written_pairs()
    declarations = " ".join(
        f"{name} x_{name} = {name}(a[2 * c]); {name} y_{name} = {name}(a[2 * c + 1]);"
        for name in _TYPES
    )
    source = _kernel(
        f"int n = 0; for (int c = 0; c < {len(_OPERANDS)}; c++) {{ bool b = c & 1;"
        f"{declarations}\n" + "\n".join(statements) + "}"
    )
    expected = [
        _convert(half, "int")
        for number, (x, y) in enumerate(_OPERANDS)
        for result in results
        for value in [_pair_value(result, x, y, number % 2 == 1)]
        for half in (value, _convert(value, "long") >> 32)
    ]
    buffers = [
        ("i", [value for pair in _OPERANDS for value in pair]),
        ("i", [0] * len(expected)),
    ]
    written = kernel_values(tmp_path, source, target, buffers, 1)[1]
    wrong = {
        results[index // 2 % len(results)]: (value, wanted)
        for index, (value, wanted) in enumerate(zip(written, expected))
        if value != wanted
    }
    assert wrong == {}


def _translated(tmp_path, target, statements, functions=""):
    path = tmp_path / "kernel.metal"
    path.write_text(_kernel(statements, functions))
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_value_that_changes_the_target_is_refused_in_hlsl(tmp_path):
    """The helper that computes in 64 bits copies the target before it is given the value."""
    functions = "long change(thread int& x) { x = 5; return 1; }\n"
    statements = "int v = a[0]; {} o[0] = v;"
    with pytest.raises(Exception, match="may modify the copied assignment target"):
        _translated(
            tmp_path, "directx", statements.format("v += change(v);"), functions
        )
    other = "int w = 1; v += change(w);"
    assert "change(w)" in _translated(
        tmp_path, "directx", statements.format(other), functions
    )


def test_slang_flips_the_signs_of_constant_wide_comparisons_only(tmp_path):
    code = _translated(
        tmp_path,
        "slang",
        "ulong n = ulong(a[0]); ulong all = ~0ul; int c = 0;"
        "for (ulong i = 0; i < n; i++) { c++; } o[0] = c; o[1] = all > 5; o[2] = n > 5;",
    )
    flips = re.findall(r"9223372036854775808", code)
    assert len(flips) == 2, code
    assert re.search(r"i < n\b", code) and re.search(r"n > 5", code)


def test_rust_converts_a_conditional_before_widening_the_return(tmp_path):
    functions = "long widen(bool c, uint u) { return c ? -1 : u; }"
    code = _translated(
        tmp_path,
        "rust",
        "o[0] = int(widen(a[0] != 0, uint(a[1])) >> 16);",
        functions,
    )
    assert "as u32) } else { u }" in code
    assert "as u64) as i64" in code


@pytest.mark.parametrize("chosen", [0, 1])
def test_rust_shifts_and_nested_integer_conversions(tmp_path, chosen):
    """Exercise both branches and a shift count wider than the stored byte."""
    source = _kernel(
        """
        bool c = a[0] != 0;
        uint u = uint(a[1]);
        o[0] = int(nested(c, u) >> 16);
        uchar x = uchar(a[2]); x >>= a[3]; o[1] = x;
        char y = char(a[2]); y >>= a[3]; o[2] = y;
        uint t[2] = {uint(~4), uint(-4)};
        o[3] = int(t[0] + t[1]); o[4] = int(t[0] - t[1]); o[5] = int(t[0] * t[1]);
        o[6] = (c ? y : x) < 0;
        o[7] = int(uint(~-7));
        o[8] = int(uint(-(3 + 7)));
        o[9] = int(ulong((c ? -1 : u) + 2L) >> 32);
        """,
        "long nested(bool c, uint u) { return c ? (u > 2 ? -(3 + 7) : u) : 3L; }",
    )
    buffers = [("i", [chosen, 9, 255, 12]), ("i", [71] * 11)]
    expected = [65535 if chosen else 0, 0, -1, -9, -1, 20, chosen, 6, -10, chosen, 71]
    assert kernel_values(tmp_path, source, "rust", buffers, 1)[1] == expected
