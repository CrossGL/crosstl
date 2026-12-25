"""The methods of Rust's integers compute what ``core`` documents, for every width and in every target."""

import math

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TYPES = ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64")
KERNEL = """
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn k(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] i: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [u32],
) {
    let a = ((i[0] as u64) << 32 | i[1] as u64) as TYPE;
    let b = ((i[2] as u64) << 32 | i[3] as u64) as TYPE;
    let n = i[4];
BODY
}
"""


def _limits(kind):
    size = int(kind[1:])
    if kind[0] == "u":
        return size, 0, (1 << size) - 1
    return size, -(1 << (size - 1)), (1 << (size - 1)) - 1


def _expected(kind, a, b, n):
    """``{method: (operand, result)}`` in Python's unbounded integers; ``None`` is an operation that overflows."""
    size, lowest, highest = _limits(kind)
    signed, modulus = lowest < 0, 1 << size

    def wrap(value):
        return (value - lowest) % modulus + lowest

    def clamp(value):
        return min(max(value, lowest), highest)

    def check(value):
        return value if lowest <= value <= highest else None

    def turned(count):
        count %= size
        bits = a % modulus
        return wrap(bits << count | bits >> (size - count))

    quotient = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
    bits = f"{a % modulus:0{size}b}"
    shift = n % size
    total = a + b
    found = {"count_ones": ("", bits.count("1")), "count_zeros": ("", bits.count("0"))}
    found["leading_zeros"] = ("", size - len(bits.lstrip("0")))
    found["leading_ones"] = ("", size - len(bits.lstrip("1")))
    found["trailing_zeros"] = ("", size - len(bits.rstrip("0")))
    found["trailing_ones"] = ("", size - len(bits.rstrip("1")))
    found["reverse_bits"] = ("", wrap(int(bits[::-1], 2)))
    swapped = int.from_bytes((a % modulus).to_bytes(size // 8, "little"), "big")
    found["swap_bytes"] = ("", wrap(swapped))
    found["rotate_left"] = ("n", turned(n))
    found["rotate_right"] = ("n", turned(-n))
    found["wrapping_shl"] = ("n", wrap(a << shift))
    found["wrapping_shr"] = ("n", a >> shift)
    for name, value in (("add", a + b), ("sub", a - b), ("mul", a * b)):
        found[f"wrapping_{name}"] = ("b", wrap(value))
        found[f"saturating_{name}"] = ("b", clamp(value))
        found[f"checked_{name}"] = ("b", check(value))
    found["wrapping_neg"] = ("", wrap(-a))
    found["wrapping_pow"] = ("n", wrap(a**n))
    found["saturating_pow"] = ("n", clamp(a**n))
    found["checked_pow"] = ("n", check(a**n))
    found["wrapping_div"] = ("b", wrap(quotient))
    found["wrapping_rem"] = ("b", a - quotient * b)
    found["checked_div"] = ("b", check(quotient))
    found["abs_diff"] = ("b", abs(a - b))
    found["midpoint"] = (
        "b",
        -(-total // 2) if total < 0 else total // 2,
    )
    if signed:
        found["unsigned_abs"] = ("", abs(a))
        found["wrapping_abs"] = ("", wrap(abs(a)))
        found["saturating_neg"] = ("", clamp(-a))
        found["signum"] = ("", (a > 0) - (a < 0))
        found["is_negative"] = ("", int(a < 0))
        found["cast_unsigned"] = ("", a % modulus)
    else:
        found["cast_signed"] = ("", a - (modulus if 2 * a >= modulus else 0))
        found["div_ceil"] = ("b", -(-a // b))
        found["is_multiple_of"] = ("b", int(a % b == 0))
        found["is_power_of_two"] = ("", int(a.bit_count() == 1))
        found["isqrt"] = ("", math.isqrt(a))
        if a:
            found["ilog2"] = ("", a.bit_length() - 1)
            found["ilog10"] = ("", len(str(a)) - 1)
    return found


def _source(kind, found):
    lines = []
    for index, (method, (operand, _result)) in enumerate(found.items()):
        value = f"a.{method}({operand})"
        if method.startswith("checked"):
            value = f"{value}.unwrap_or(7 as {kind})"
        lines.append(f"    let v{index} = {value}; o[{index}] = v{index} as u32;")
    return KERNEL.replace("TYPE", kind).replace("BODY", "\n".join(lines))


def _operands(kind):
    size, lowest, highest = _limits(kind)
    if lowest < 0:
        return [(lowest, -1, 1), (highest // 3 * -2, highest // 5, 3)]
    return [(highest, highest - 1, size + 1), (highest // 7 * 4, highest // 9, 2)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("kind", TYPES)
def test_methods_of_integers(tmp_path, kind, target):
    for a, b, n in _operands(kind):
        found = _expected(kind, a, b, n)
        words = [(value >> shift) & 0xFFFFFFFF for value in (a, b) for shift in (32, 0)]
        buffers = [("I", [*words, n]), ("I", [0] * len(found))]
        source = _source(kind, found)
        result = kernel_values(tmp_path, source, target, buffers, 1, ".rs")[1]
        expected = {
            method: (7 if value is None else value) & 0xFFFFFFFF
            for method, (_operand, value) in found.items()
        }
        assert dict(zip(found, result)) == expected


@pytest.mark.parametrize("target", ("metal", "opencl", "cuda", "hip", "mojo"))
def test_methods_of_integers_translate(tmp_path, target):
    path = tmp_path / "k.rs"
    path.write_text(_source("u32", _expected("u32", 9, 5, 2)))
    assert "rotate_left(" in crosstl.translate(str(path), backend=target)


def test_a_literal_with_a_narrow_suffix_keeps_its_width(tmp_path):
    source = KERNEL.replace("TYPE", "u32").replace(
        "BODY",
        "    let c = 0x81u8; o[0] = c.rotate_left(1) as u32; o[1] = u16::rotate_left(0x8001, 1) as u32;\n"
        "    o[2] = (a as u32).rotate_left(4) + b + n;",
    )
    buffers = [("I", [0, 0x10000001, 0, 2, 1]), ("I", [0] * 3)]
    result = kernel_values(tmp_path, source, "vulkan", buffers, 1, ".rs")
    assert result[1] == [3, 3, 0x14]
