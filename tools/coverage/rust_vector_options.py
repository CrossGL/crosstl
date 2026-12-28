"""Glam's checked integer vector probes. Store every component and a final Some/None word."""

from .model import Feature, Type

# Some(zero) and None have the same defaulted value. Read the tag from the very same Option.
_VECTOR = (
    "{{ let opt = {}; opt.unwrap_or_default().extend("
    "if opt.is_some() {{ 1 }} else {{ 0 }}) }}"
)
READINGS = {
    "Option<IVec3>": (Type("int", (4,)), _VECTOR),
    "Option<UVec3>": (Type("uint", (4,)), _VECTOR),
    "Option<u32>": (
        Type("uint", (2,)),
        "{{ let opt = {}; UVec2::new(opt.unwrap_or_default(), if opt.is_some() {{ 1 }} else {{ 0 }}) }}",
    ),
}


def _sum(operator: str, unsigned: bool = False) -> str:
    # The two 32-bit operands, whether signed or unsigned, and the exact sum fit in a signed 64-bit word.
    # A single out-of-range component discards the entire vector.
    low, high = (
        ("0", "0xffffffffu") if unsigned else ("(-2147483647 - 1)", "2147483647")
    )
    values = [
        f"(int64_t({{0}}.{lane}) {operator} int64_t({{1}}.{lane}))" for lane in "xyz"
    ]
    valid = " && ".join(
        f"({v} >= int64_t({low}) && {v} <= int64_t({high}))" for v in values
    )
    vector, scalar = ("uvec4", "uint") if unsigned else ("ivec4", "int")
    words = ", ".join(f"{scalar}({v})" for v in values)
    return f"({valid} ? {vector}({words}, 1) : {vector}(0))"


def _division() -> str:
    # Test both exceptional cases before evaluating the quotient.
    valid = " && ".join(
        f"({{1}}.{k} != 0 && ({{0}}.{k} != (-2147483647 - 1) || {{1}}.{k} != -1))"
        for k in "xyz"
    )
    return f"({valid} ? ivec4({{0}} / {{1}}, 1) : ivec4(0))"


def _distance() -> str:
    total = " + ".join(f"uint64_t(absdiff({{0}}.{k}, {{1}}.{k}))" for k in "xyz")
    return (
        f"(({total}) <= uint64_t(0xffffffffu) ? uvec2(uint({total}), 1u) : uvec2(0u))"
    )


SPELLINGS = {
    "IVec3::checked_add": _sum("+"),
    "IVec3::checked_sub": _sum("-"),
    "IVec3::checked_add_unsigned": _sum("+"),
    "IVec3::checked_sub_unsigned": _sum("-"),
    "UVec3::checked_add_signed": _sum("+", unsigned=True),
    "IVec3::checked_div": _division(),
    "IVec3::checked_manhattan_distance": _distance(),
}


def is_checked_vector(feature: Feature) -> bool:
    return (
        feature.language == "rust"
        and feature.name in SPELLINGS
        and feature.signature is not None
        and feature.signature.result.opaque in READINGS
    )


def seed_checked_inputs(buffer: str, data) -> None:
    """Include both valid and invalid vectors. Adjacent invocations share words."""
    lo, hi, top = -(1 << 31), (1 << 31) - 1, (1 << 32) - 1
    if buffer == "iin":
        # Equal operand types read the second vector three words later. Cover overflow in either direction,
        # division by zero and MIN/-1, Manhattan distances at and beyond u32::MAX, and exact zeros.
        rows = [
            (hi, -7, 35, 1, -3, 9),
            (lo, -1, 5, -1, 2, 0),
            (lo, 4, 7, hi, 3, 10),
            (lo, 2, 3, hi, 2, 3),
            (lo, -11, 0, 1, 3, -7),
            (4, -7, 7, 0, 0, 0),
        ]
    elif buffer == "uin":
        # Mixed operands read the same index in each buffer.
        rows = [
            (1, 7, 2, top, 1, 0),
            (top, 2, 1, 3, 4, 0),
            (0, 0, 0, top, top, top),
            (top, 1, 2, 1 << 31, 0, 3),
        ]
    else:
        return
    for i, row in enumerate(rows):
        data[i * 6 : i * 6 + 6] = row
