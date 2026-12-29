"""Integer dot products of GLSL's GL_EXT_integer_dot_product and SPIR-V's SPV_KHR_integer_dot_product.

``dotEXT(a, b)`` adds the products of the components, ``dotAccSatEXT(a, b, c)`` adds ``c`` as well and clamps the exact
sum to the result type. The packed forms take four 8-bit components in each 32-bit operand. SPIR-V has the same
operations as ``OpSDot``, ``OpUDot`` and ``OpSUDot`` (signed ``a``, unsigned ``b``), which its importer writes as
GLSL's functions with operands of that signedness.

:func:`lower_integer_dot_products` writes them for every target:

- a packed product of two signed or two unsigned operands is ``dot4add_i8packed(a, b, 0)`` or ``dot4add_u8packed``,
  which HLSL, Slang and WGSL have as instructions;
- the other products are sums of 32-bit unsigned products. Their low 32 bits are the result, for signed operands too;
- a saturating sum adds the upper and lower halves of the products apart, so it never overflows before the clamp. That
  takes products of 32 bits. With 32-bit components, only the last addition saturates: SPIR-V leaves the result undefined
  if the products or their sum overflow.

A 64-bit product keeps its call, which is refused.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_definitions import PREFIX, parsed_function
from .helpers import HELPER_MARK
from .hub_types import INT32, UINT32, call_name, iter_functions
from .integer_types import replace_call
from .rewrite import call, clone
from .scoped_walk import ScopedWalker

__all__ = ["GLSL_DOT_PRODUCTS", "lower_integer_dot_products"]

_CROSSGL = frozenset({"", "cgl", "crossgl"})
_MARK = "integer_dot_products"
# GLSL's names: whether the operands are packed and whether the sum saturates.
GLSL_DOT_PRODUCTS = {
    "dotEXT": (False, False),
    "dotAccSatEXT": (False, True),
    "dotPacked4x8EXT": (True, False),
    "dotPacked4x8AccSatEXT": (True, True),
}
_LANES = "xyzw"


def lower_integer_dot_products(program, target) -> int:
    """Write the integer dot products of ``program`` for ``target``; returns how many there were."""
    if str(target or "") in _CROSSGL or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Lowering(program)
    walker.run_program()
    if walker.helpers:
        added = []
        for text in walker.helpers.values():
            function = clone(parsed_function(text))
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
        program.functions = [*added, *(program.functions or [])]
    return walker.count


class _Lowering(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.declared = {function.name for function in iter_functions(program)}
        self.helpers = {}
        self.count = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        operands = list(node.arguments or [])
        if name in self.declared or name not in GLSL_DOT_PRODUCTS:
            return
        packed, saturates = GLSL_DOT_PRODUCTS[name]
        if len(operands) != 2 + saturates:
            return
        types = [self.scope.infer(operand) for operand in operands[:2]]
        if None in types or types[0].lanes != types[1].lanes:
            return
        signs = types[0].kind + types[1].kind
        if signs == "ui":
            signs = "iu"
            operands[:2] = operands[1::-1]
            types.reverse()
        written = self.product(signs, types, operands, packed, saturates)
        if written is not None:
            replace_call(node, written)
            self.count += 1

    def product(self, signs, types, operands, packed, saturates):
        bits = max(value.bits for value in types)
        lanes = 4 if packed else types[0].lanes
        if bits > 32 or (packed and (bits != 32 or types[0].lanes != 1)) or lanes < 2:
            return None
        result = INT32 if "i" in signs else UINT32
        a, b, *accumulated = operands
        if packed:
            if not saturates and signs in ("ii", "uu"):
                name = f"dot4add_{signs[0]}8packed"
                zero = A.LiteralNode(0, A.PrimitiveType(_scalar(result)))
                written = call(name, [_word(a, types[0]), _word(b, types[1]), zero])
                return _typed(written, result)
            sides = [
                call(self.bytes(sign), [_word(operand, value)])
                for sign, operand, value in zip(signs, (a, b), types)
            ]
        else:
            sides = [_widened(a, signs[0], lanes), _widened(b, signs[1], lanes)]
        if saturates and (packed or bits <= 16):
            sides = [_vector(side, result, lanes) for side in sides]
            total = call(self.saturating(result, lanes), [*sides, accumulated[0]])
            return _typed(total, result)
        sides = [_vector(side, UINT32, lanes) for side in sides]
        total = _typed(call(self.wrapping(lanes), sides), UINT32)
        if saturates:
            added = call(self.accumulating(result), [total, accumulated[0]])
            return _typed(added, result)
        return total if result == UINT32 else _typed(call("int", [total]), result)

    def bytes(self, sign):
        """The helper that splits a word into four signed or unsigned components."""
        name = f"{PREFIX}dot_bytes_{sign}"
        value = "int(v << {0}u) >> 24" if sign == "i" else "(v >> {0}u) & 255u"
        shifts = (24, 16, 8, 0) if sign == "i" else (0, 8, 16, 24)
        vector = "ivec4" if sign == "i" else "uvec4"
        parts = ", ".join(value.format(shift) for shift in shifts)
        self.helpers.setdefault(
            name, f"{vector} {name}(uint v) {{ return {vector}({parts}); }}"
        )
        return name

    def wrapping(self, lanes):
        name = f"{PREFIX}dot_u{lanes}"
        total = " + ".join(f"a.{lane} * b.{lane}" for lane in _LANES[:lanes])
        self.helpers.setdefault(
            name,
            f"uint {name}(uvec{lanes} a, uvec{lanes} b) {{ return {total}; }}",
        )
        return name

    def accumulating(self, result):
        """The helper that adds ``c`` to a sum of products and clamps."""
        name = f"{PREFIX}dot_add_{result.kind}"
        text = (
            f"""int {name}(uint sum, int c) {{
                int a = int(sum);
                int total = int(sum + uint(c));
                if (a >= 0 && c > 0 && total < 0) {{ return 2147483647; }}
                if (a < 0 && c < 0 && total >= 0) {{ return -2147483647 - 1; }}
                return total;
            }}"""
            if result == INT32
            else f"""uint {name}(uint sum, uint c) {{
                uint total = sum + c;
                return total < sum ? 4294967295u : total;
            }}"""
        )
        self.helpers.setdefault(name, text)
        return name

    def saturating(self, result, lanes):
        """The helper that adds the products and ``c`` in two halves and clamps the sum."""
        signed = result == INT32
        name = f"{PREFIX}dot_sat_{result.kind}{lanes}"
        scalar, vector = ("int", "ivec") if signed else ("uint", "uvec")
        suffix = "" if signed else "u"
        products = [f"a.{lane} * b.{lane}" for lane in _LANES[:lanes]]
        terms = "\n".join(
            f"    p = {product};\n    high += p >> 16u;\n    low += p & 65535{suffix};"
            for product in products
        )
        clamp = (
            "    if (high > 32767) { return 2147483647; }\n"
            "    if (high < -32768) { return -2147483647 - 1; }\n"
            "    return int((uint(high) << 16u) | uint(low & 65535));"
            if signed
            else "    if (high > 65535u) { return 4294967295u; }\n"
            "    return (high << 16u) | (low & 65535u);"
        )
        self.helpers.setdefault(
            name,
            f"{scalar} {name}({vector}{lanes} a, {vector}{lanes} b, {scalar} c) {{\n"
            f"    {scalar} p;\n"
            f"    {scalar} high = c >> 16u;\n"
            f"    {scalar} low = c & 65535{suffix};\n"
            f"{terms}\n"
            f"    high += low >> 16u;\n"
            f"{clamp}\n}}",
        )
        return name


def _scalar(value):
    return "int" if value.kind == "i" else "uint"


def _typed(node, value):
    node.annotations["cgl_rule_type"] = value
    return node


def _word(operand, value):
    return operand if value == UINT32 else call("uint", [operand])


def _widened(operand, sign, lanes):
    """``operand`` as a 32-bit vector of its own signedness, which extends its components."""
    value = INT32 if sign == "i" else UINT32
    return _vector(operand, value, lanes)


def _vector(operand, value, lanes):
    name = f"{'ivec' if value.kind == 'i' else 'uvec'}{lanes}"
    if call_name(operand) == name:
        return operand
    return _typed(call(name, [operand]), value.with_lanes(lanes))
