"""PTX instructions without a state in the inline assembly of CUDA functions, as CUDA source without them.

``asm("bfe.u32 %0, %1, 4, 8;" : "=r"(bits) : "r"(x));`` holds one instruction that computes one register from others
(PTX ISA, "Integer Arithmetic", "Floating-Point", "Logic and Shift" and "Data Movement Instructions").
:func:`ptx_instruction_call` turns such a statement into a call that names the register of the result first.
:mod:`.library_functions` knows the types of the operands: it reads the function of
:func:`ptx_instruction_definition` with the program, and :func:`assign_ptx_result` makes the call an assignment.
A statement with several instructions, with a carry flag or with any other instruction stays as it is, and
the generators refuse it.
"""

from __future__ import annotations

import re

from .CudaAst import AssignmentNode, FunctionCallNode

__all__ = [
    "assign_ptx_result",
    "is_half_conversion",
    "is_ptx_function",
    "ptx_function_name",
    "ptx_instruction_call",
    "ptx_instruction_definition",
]

_INSTRUCTION = re.compile(r"\s*([a-z][a-z0-9]*(?:\.[a-z0-9]+)+)\s+([^;{}|]+);\s*")
_OPERAND = re.compile(r"%(?:(\d+)|\[(\w+)\])")
_NUMBER = re.compile(r"-?(?:0[xX][0-9a-fA-F]+|\d+)U?")
# The calls that stand for the assembly, and the functions that they call in the end.
_CALL, _FUNCTION = "cgl_asm_", "cgl_ptx_"

_U, _S, _F, _H = "unsigned int", "int", "float", "unsigned short"
_WIDE = {_U: "unsigned long long", _S: "long long"}

_FIELD = (
    "  const unsigned int at = b & 255u, count = c & 255u;\n"
    "  if (count == 0u) return 0;\n"
)
_BFE = {
    # Positions behind the last bit read zeros, or copies of the sign.
    "bfe.u32": (
        _U,
        (_U, _U, _U),
        f"{_FIELD}  const unsigned int bits = at > 31u ? 0u : a >> at;\n"
        "  return count > 31u ? bits : bits & ((1u << count) - 1u);\n",
    ),
    "bfe.s32": (
        _S,
        (_S, _U, _U),
        f"{_FIELD}  if (at > 31u || at + count > 31u) return a >> (at > 31u ? 31u : at);\n"
        "  return (int)((unsigned int)a << (32u - at - count)) >> (32u - count);\n",
    ),
}
_BFI = (
    _U,
    (_U, _U, _U, _U),
    "  const unsigned int at = c & 255u, count = d & 255u;\n"
    "  if (count == 0u || at > 31u) return b;\n"
    "  const unsigned int mask = (count > 31u ? 0xFFFFFFFFu : (1u << count) - 1u) << at;\n"
    "  return (b & ~mask) | ((a << at) & mask);\n",
)
# The table's bit ``4 a + 2 b + c`` is the result for these three bits.
_LOP3 = (
    _U,
    (_U, _U, _U, _U),
    "  unsigned int bits = 0u;\n"
    "  for (unsigned int i = 0u; i < 8u; ++i)\n"
    "    if ((d >> i) & 1u) bits |= ((i & 4u) != 0u ? a : ~a) & ((i & 2u) != 0u ? b : ~b) & ((i & 1u) != 0u ? c : ~c);\n"
    "  return bits;\n",
)
# Each selector names a byte of ``b:a``, or eight copies of its sign.
_PRMT = (
    _U,
    (_U, _U, _U),
    "  unsigned int bits = 0u;\n"
    "  for (unsigned int i = 0u; i < 4u; ++i) {\n"
    "    const unsigned int select = (c >> (4u * i)) & 15u;\n"
    "    const unsigned int byte = (((select & 4u) != 0u ? b : a) >> (8u * (select & 3u))) & 255u;\n"
    "    bits |= ((select & 8u) == 0u ? byte : byte > 127u ? 255u : 0u) << (8u * i);\n"
    "  }\n"
    "  return bits;\n",
)


def _expression(result, parameters, text):
    return result, parameters, f"  return {text};\n"


def _integers():
    table = {}
    for suffix, kind in (("u32", _U), ("s32", _S)):
        wide = _WIDE[kind]
        product = f"({wide})a * ({wide})b"
        two, three = (kind, kind), (kind, kind, kind)
        table.update(
            {
                f"add.{suffix}": _expression(kind, two, "a + b"),
                f"sub.{suffix}": _expression(kind, two, "a - b"),
                f"min.{suffix}": _expression(kind, two, "a < b ? a : b"),
                f"max.{suffix}": _expression(kind, two, "a > b ? a : b"),
                f"mul.lo.{suffix}": _expression(kind, two, "a * b"),
                f"mul.hi.{suffix}": _expression(
                    kind, two, f"({kind})(({product}) >> 32)"
                ),
                f"mul.wide.{suffix}": _expression(wide, two, product),
                f"mad.lo.{suffix}": _expression(kind, three, "a * b + c"),
                f"mad.hi.{suffix}": _expression(
                    kind, three, f"({kind})(({product}) >> 32) + c"
                ),
                f"sad.{suffix}": _expression(
                    kind, three, "c + (a < b ? b - a : a - b)"
                ),
                # Shifts by 32 and more leave zeros, or copies of the sign.
                f"shr.{suffix}": (
                    kind,
                    (kind, _U),
                    "  return b > 31u ? "
                    + ("0u" if kind == _U else "a >> 31")
                    + " : a >> b;\n",
                ),
            }
        )
    return table


_TABLE = {
    **_BFE,
    **_integers(),
    "bfi.b32": _BFI,
    "lop3.b32": _LOP3,
    "prmt.b32": _PRMT,
    "shl.b32": _expression(_U, (_U, _U), "b > 31u ? 0u : a << b"),
    "and.b32": _expression(_U, (_U, _U), "a & b"),
    "or.b32": _expression(_U, (_U, _U), "a | b"),
    "xor.b32": _expression(_U, (_U, _U), "a ^ b"),
    "not.b32": _expression(_U, (_U,), "~a"),
    "neg.s32": _expression(_S, (_S,), "-a"),
    "abs.s32": _expression(_S, (_S,), "abs(a)"),
    "popc.b32": _expression(_U, (_U,), "(unsigned int)__popc(a)"),
    "clz.b32": _expression(_U, (_U,), "(unsigned int)__clz((int)a)"),
    "brev.b32": _expression(_U, (_U,), "__brev(a)"),
    "shf.l.wrap.b32": _expression(_U, (_U, _U, _U), "__funnelshift_l(a, b, c)"),
    "shf.l.clamp.b32": _expression(_U, (_U, _U, _U), "__funnelshift_lc(a, b, c)"),
    "shf.r.wrap.b32": _expression(_U, (_U, _U, _U), "__funnelshift_r(a, b, c)"),
    "shf.r.clamp.b32": _expression(_U, (_U, _U, _U), "__funnelshift_rc(a, b, c)"),
    "mov.b32": _expression(_U, (_U,), "a"),
    "mov.u32": _expression(_U, (_U,), "a"),
    "mov.s32": _expression(_S, (_S,), "a"),
    "mov.f32": _expression(_F, (_F,), "a"),
    "cvt.f32.f16": _expression(_F, (_H,), "__half2float(__ushort_as_half(a))"),
    "cvt.rn.f32.s32": _expression(_F, (_S,), "(float)a"),
    "cvt.rn.f32.u32": _expression(_F, (_U,), "(float)a"),
    "add.rn.f32": _expression(_F, (_F, _F), "a + b"),
    "sub.rn.f32": _expression(_F, (_F, _F), "a - b"),
    "mul.rn.f32": _expression(_F, (_F, _F), "a * b"),
    "div.rn.f32": _expression(_F, (_F, _F), "a / b"),
    "fma.rn.f32": _expression(_F, (_F, _F, _F), "fmaf(a, b, c)"),
    "rcp.rn.f32": _expression(_F, (_F,), "1.0f / a"),
    "sqrt.rn.f32": _expression(_F, (_F,), "sqrtf(a)"),
}
_NAMES = {_CALL + opcode.replace(".", "_"): opcode for opcode in _TABLE}


def _instruction(node):
    """The opcode and the operands of the only instruction in the inline assembly ``node``, or ``None``."""
    template = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', node.template))
    return _INSTRUCTION.fullmatch(re.sub(r"\\[nrt]", " ", template))


def is_half_conversion(node):
    """Whether ``node`` is the conversion that :mod:`.ptx_half` writes, which only reads and writes registers."""
    match = _instruction(node)
    return match is not None and match[1] == "cvt.rn.f16.f32"


def ptx_instruction_call(node):
    """The call that stands for the inline assembly ``node``, or ``None`` when it holds anything else."""
    match = _instruction(node)
    if match is None or match[1] not in _TABLE or len(node.outputs) != 1:
        return None
    written, *read = (text.strip() for text in match[2].split(","))
    every = [*node.outputs, *node.inputs]
    if _operand(written, every) is not node.outputs[0]:
        return None
    # ``+r`` and an input ``0`` read the register of the result.
    values = []
    for text in read:
        operand = _operand(text, every)
        if operand is not None:
            values.append(operand.expression)
        elif _NUMBER.fullmatch(text):
            values.append(text.replace("U", "u"))
        else:
            return None
    if len(values) != len(_TABLE[match[1]][1]) or None in values:
        return None
    name = _CALL + match[1].replace(".", "_")
    return FunctionCallNode(name, [node.outputs[0].expression, *values])


def is_ptx_function(name):
    return name in _NAMES


def ptx_function_name(name, count):
    """The name of the function for the call ``name`` with the ``count``-th combination of operand types."""
    return _FUNCTION + name[len(_CALL) :] + (f"_{count}" if count else "")


def assign_ptx_result(node, name, function, kind):
    """Turn the call ``node`` of the instruction ``name`` into ``result = function(...)``, in place.

    ``kind`` is the type of the variable that takes the result, whose bits the instruction writes.
    """
    result = _TABLE[_NAMES[name]][0]
    call = FunctionCallNode(function, node.args[1:])
    words = str(kind or "").split()
    if "float" in words and result in (_U, _S):
        call = FunctionCallNode("__uint_as_float", [call])
    elif result == _F and _is_integer(words):
        call = FunctionCallNode("__float_as_uint", [call])
    elif result == _H and {"half", "__half"} & set(words):
        call = FunctionCallNode("__ushort_as_half", [call])
    assignment = AssignmentNode(node.args[0], call)
    node.__class__ = AssignmentNode
    node.__dict__.clear()
    node.__dict__.update(vars(assignment))


def _operand(text, every):
    match = _OPERAND.fullmatch(text)
    if match is None:
        return None
    if match[2]:
        return next((o for o in every if o.symbolic_name == match[2]), None)
    return every[int(match[1])] if int(match[1]) < len(every) else None


def ptx_instruction_definition(name, function, types=()):
    """The CUDA source of the function ``function`` for the call ``name`` of :func:`ptx_instruction_call`.

    ``types`` holds the types of the operands that it reads, as the program declares them: a register holds the bits of a ``float``
    where the instruction reads an integer, and the other way round.
    """
    result, kinds, body = _TABLE[_NAMES[name]]
    parameters, reads = [], []
    for index, kind in enumerate(kinds):
        letter = "abcd"[index]
        given = str(types[index] if index < len(types) else "").split()
        is_float = "float" in given
        if is_float and kind != _F:
            parameters.append(f"float {letter}_bits")
            reads.append(
                f"  const {kind} {letter} = ({kind})__float_as_uint({letter}_bits);\n"
            )
        elif kind == _F and given and not is_float and _is_integer(given):
            parameters.append(f"unsigned int {letter}_bits")
            reads.append(f"  const float {letter} = __uint_as_float({letter}_bits);\n")
        else:
            parameters.append(f"{kind} {letter}")
    return (
        f"static __device__ {result} {function}({', '.join(parameters)}) {{\n"
        f"{''.join(reads)}{body}}}\n"
    )


def _is_integer(words):
    return bool({"int", "unsigned", "int32_t", "uint32_t", "uint"} & set(words))
