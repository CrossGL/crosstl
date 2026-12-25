"""Bodies of the helpers that carry out atomic operations on ``float`` values in HLSL output.

Direct3D has interlocked functions for integers, and two on ``float`` values: ``InterlockedExchange`` and the
compare-exchange that compares bits, ``InterlockedCompareExchangeFloatBitwise`` (HLSL "Interlocked functions"). An
addition, minimum or maximum repeats a compare-exchange until no other invocation has written the value in between,
as GLSL output does. HLSL output refused all but the addition and the exchange on a structured buffer's element, all
of them on a byte-address buffer, and wrote ``InterlockedMax(s, 2.0)`` for a group-shared ``float``, which DXC
rejects.

A value is stored as a ``float`` or, in a byte-address buffer or behind a word view, as an integer word.
"""

from __future__ import annotations

__all__ = [
    "COMPARE_EXCHANGES",
    "FLOAT_ATOMICS",
    "float_atomic_body",
    "generate_byte_address_float_atomic",
    "word_float_atomic_body",
]

COMPARE_EXCHANGES = frozenset({"atomicCompSwap", "atomicCompareExchange"})
FLOAT_ATOMICS = COMPARE_EXCHANGES | {
    "atomicLoad",
    "atomicStore",
    "atomicExchange",
    "atomicAdd",
    "atomicMin",
    "atomicMax",
}


def _updated(operation, current, value):
    if operation == "atomicAdd":
        return f"{current} + {value}"
    return f"{'min' if operation == 'atomicMin' else 'max'}({current}, {value})"


def _loop(names, kind, first_read, desired, exchange, matched, result):
    observed, expected = names["observed"], names["expected"]
    return (
        f"    {kind} {observed};\n"
        f"    {first_read};\n"
        "    [allow_uav_condition]\n"
        "    while (true) {\n"
        f"        {kind} {expected} = {observed};\n"
        f"        precise float {names['desired']} = {desired};\n"
        f"        {exchange};\n"
        f"        if ({matched}) {{\n"
        f"            {names['original']} = {result};\n"
        "            return;\n"
        "        }\n"
        "    }\n"
    )


def float_atomic_body(operation, target, names):
    """The body for a ``target`` that is a ``float``."""
    exchange = "InterlockedCompareExchangeFloatBitwise"
    original, value = names["original"], names["value"]
    if operation == "atomicLoad":
        # Equal compare and replacement bits make this an atomic read that changes nothing.
        return f"    {exchange}({target}, 0.0f, 0.0f, {original});\n"
    if operation in {"atomicExchange", "atomicStore"}:
        return f"    InterlockedExchange({target}, {value}, {original});\n"
    if operation in COMPARE_EXCHANGES:
        return f"    {exchange}({target}, {names['compare']}, {value}, {original});\n"
    observed, expected = names["observed"], names["expected"]
    return _loop(
        names,
        "float",
        f"{exchange}({target}, 0.0f, 0.0f, {observed})",
        _updated(operation, expected, value),
        f"{exchange}({target}, {expected}, {names['desired']}, {observed})",
        f"asuint({observed}) == asuint({expected})",
        expected,
    )


def word_float_atomic_body(operation, target, names, word, call=None):
    """The body for a ``target`` that is an integer of the type ``word``, ``int`` or ``uint``.

    ``call(intrinsic, arguments)`` spells an interlocked call; by default the target is its first argument.
    """
    call = call or (
        lambda intrinsic, arguments: f"{intrinsic}({target}, {', '.join(arguments)})"
    )
    zero = "0u" if word == "uint" else "0"
    to_bits = f"as{word}"
    observed, expected = names["observed"], names["expected"]
    original, value = names["original"], names["value"]
    read = call("InterlockedOr", [zero, observed])
    if operation == "atomicLoad":
        single = read
    elif operation in {"atomicExchange", "atomicStore"}:
        single = call("InterlockedExchange", [f"{to_bits}({value})", observed])
    elif operation in COMPARE_EXCHANGES:
        single = call(
            "InterlockedCompareExchange",
            [f"{to_bits}({names['compare']})", f"{to_bits}({value})", observed],
        )
    else:
        return _loop(
            names,
            word,
            read,
            _updated(operation, f"asfloat({expected})", value),
            call(
                "InterlockedCompareExchange",
                [expected, f"{to_bits}({names['desired']})", observed],
            ),
            f"{observed} == {expected}",
            f"asfloat({expected})",
        )
    return (
        f"    {word} {observed};\n"
        f"    {single};\n"
        f"    {original} = asfloat({observed});\n"
    )


def generate_byte_address_float_atomic(name, operation):
    """A function that carries out ``operation`` on the ``float`` at a byte address and returns its old value."""
    roles = ("compare", "value", "original", "observed", "expected", "desired")
    names = {role: role for role in roles}
    operands = ["value"] if operation != "atomicLoad" else []
    if operation in COMPARE_EXCHANGES:
        operands.insert(0, "compare")
    parameters = [
        "RWByteAddressBuffer buffer",
        "uint offset",
        *(f"float {operand}" for operand in operands),
    ]
    body = word_float_atomic_body(
        operation,
        None,
        names,
        "uint",
        lambda intrinsic, arguments: f"buffer.{intrinsic}(offset, {', '.join(arguments)})",
    ).replace("return;", "return original;")
    if operation in {"atomicAdd", "atomicMin", "atomicMax"}:
        return f"float {name}({', '.join(parameters)}) {{\n    float original;\n{body}}}\n\n"
    return (
        f"float {name}({', '.join(parameters)}) {{\n    float original;\n{body}"
        "    return original;\n}\n\n"
    )
