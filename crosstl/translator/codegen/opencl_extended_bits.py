"""OpenCL C extended bit operations, including devices without cl_khr_extended_bit_ops."""

from ..semantics.opencl_intrinsics import EXTENDED_BITS
from .opencl_refusals import refuse
from .opencl_types import spell, value

_ALIASES = {"bitfieldInsert": "bitfield_insert", "bitfieldReverse": "bit_reverse"}
BIT_FUNCTIONS = frozenset((*EXTENDED_BITS, *_ALIASES, "bitfieldExtract"))


def lower_bit_call(gen, name, texts, types):
    """The native extract's name fixes the result sign. CrossGL uses the base sign."""
    if not types or not types[0].is_integer:
        refuse(f"function: {name} needs an integer base")
    base = types[0]
    if name == "bitfieldExtract":
        suffix = "signed" if base.value.kind == "i" else "unsigned"
        op = f"bitfield_extract_{suffix}"
    elif name in _ALIASES:
        op = _ALIASES[name]
    elif name in EXTENDED_BITS:
        op = name
    else:
        refuse(f"function: unknown OpenCL bit operation '{name}'")
    if len(types) != EXTENDED_BITS[op]:
        refuse(f"function: {name} takes {EXTENDED_BITS[op]} arguments")
    if op == "bitfield_insert" and types[1] != base:
        refuse(f"function: {name} needs matching base and insert operands")
    if op != "bit_reverse" and any(
        not (t.is_scalar and t.is_integer) for t in types[-2:]
    ):
        refuse(f"function: {name} takes scalar integer offsets and counts")
    result = base
    if op.startswith("bitfield_extract"):
        kind = "i" if op.endswith("_signed") else "u"
        result = value(kind, base.value.bits, base.lanes)
    helper = gen.require_built_helper(
        (op, spell(base)), lambda: _definition(op, base, result)
    )
    return f"{helper}({', '.join(texts)})", result


def _definition(op, base, result):
    src, dst = spell(base), spell(result)
    helper = f"cgl_{op}_{src}"
    params = [f"{src} x"]
    if op == "bitfield_insert":
        params.append(f"{src} y")
    if op != "bit_reverse":
        params.extend(["uint offset", "uint count"])
    args = ", ".join(param.split()[-1] for param in params)
    lines = [
        f"static inline {dst} {helper}({', '.join(params)}) {{",
        "#if defined(cl_khr_extended_bit_ops) || __OPENCL_C_VERSION__ >= 310",
        f"    return {op}({args});",
        "#else",
    ]
    lines.extend(f"    {line}" for line in _portable(op, base, result))
    lines.extend(["#endif", "}"])
    return helper, "\n".join(lines)


def _portable(op, base, result):
    """Operate on unsigned bits. Widen narrow scalars to avoid signed integer promotions."""
    n = base.value.bits
    unsigned = spell(value("u", n, base.lanes))
    word = "uint" if n < 32 and base.is_scalar else unsigned
    suffix = "ul" if n == 64 else "u"
    full = (1 << n) - 1
    if op != "bit_reverse":
        # A zero-length field can start one bit past the top bit. Never shift by n.
        empty = "x" if op == "bitfield_insert" else f"({spell(result)})(0)"
        yield f"if (count == 0u) return {empty};"
    yield f"{word} bits = as_{unsigned}(x);"
    if op == "bit_reverse":
        # Exchange adjacent bits, pairs, nibbles and progressively larger blocks.
        width = 1
        while width < n:
            mask = full // ((1 << width) + 1)
            literal = f"({word})(0x{mask:x}{suffix})"
            yield f"bits = ((bits & {literal}) << {width}) | ((bits >> {width}) & {literal});"
            width *= 2
    else:
        yield f"{word} mask = ({word})(0x{full:x}{suffix} >> ({n}u - count));"
        if op == "bitfield_insert":
            yield f"{word} inserted = as_{unsigned}(y);"
            yield "bits = bitselect(bits, inserted << offset, mask << offset);"
        else:
            yield "bits = (bits >> offset) & mask;"
            if result.value.kind == "i":
                yield f"{word} sign = ({word})(1) << (count - 1u);"
                yield "bits = (bits ^ sign) - sign;"
    narrowed = "bits" if unsigned == word else f"({unsigned})bits"
    if result.value.kind == "i":
        narrowed = f"as_{spell(result)}({narrowed})"
    yield f"return {narrowed};"
