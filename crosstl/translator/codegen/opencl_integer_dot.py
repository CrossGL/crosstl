"""OpenCL C integer dot products of two groups of four bytes."""

from ..semantics.opencl_intrinsics import PACKED_DOTS
from .opencl_refusals import refuse
from .opencl_types import INT, UINT, spell


def is_byte_vector(t):
    return t.is_integer and t.lanes == 4 and t.value.bits == 8


def integer_dot(gen, name, texts, types):
    accumulate = name.startswith("dot_acc_sat")
    count = 3 if accumulate else 2
    if len(types) != count:
        refuse(f"function: {name} takes {count} arguments")
    packed = name in PACKED_DOTS
    if packed:
        # The helper's uint parameters apply the same scalar conversions as
        # OpenCL C. A plain integer literal need not have a u suffix.
        if not all(t.is_scalar and t.is_integer for t in types[:2]):
            refuse(f"function: {name} takes two packed integer words")
        signs = PACKED_DOTS[name]
    else:
        if not all(map(is_byte_vector, types[:2])):
            refuse(f"function: {name} takes four-lane vectors of 8-bit integers")
        signs = "".join("s" if t.value.kind == "i" else "u" for t in types[:2])
    result = UINT if signs == "uu" else INT
    if accumulate and not (types[2].is_scalar and types[2].is_integer):
        refuse(f"function: {name} takes a scalar integer accumulator")
    helper = gen.require_built_helper(
        ("integer-dot", name, signs),
        lambda: _definition(name, signs, packed, accumulate, spell(result)),
    )
    return f"{helper}({', '.join(texts)})", result


def _definition(name, signs, packed, accumulate, result):
    function = f"cgl_{name}" if packed else f"cgl_{name}_{signs}"
    feature = "__opencl_c_integer_dot_product_input_4x8bit"
    if packed:
        feature += "_packed"
    parameters, operands = [], []
    for variable, sign in zip("xy", signs):
        vector = "char4" if sign == "s" else "uchar4"
        parameters.append(f"{'uint' if packed else vector} {variable}")
        # Both words use the same byte order. Permuting their lanes together
        # does not change the sum, even on a big-endian device.
        operand = f"as_{vector}({variable})" if packed else variable
        operands.append(f"convert_{result}4({operand})")
    args = "x, y"
    if accumulate:
        parameters.append(f"{result} acc")
        args += ", acc"
    # All products and their sum fit in 32 bits. Saturate just once at the end.
    final = "add_sat(total, acc)" if accumulate else "total"
    return function, (
        f"static inline {result} {function}({', '.join(parameters)}) {{\n"
        f"#if defined({feature})\n"
        f"    return {name}({args});\n"
        "#else\n"
        f"    {result}4 p = {operands[0]} * {operands[1]};\n"
        f"    {result} total = (p.x + p.y) + (p.z + p.w);\n"
        f"    return {final};\n"
        "#endif\n"
        "}"
    )
