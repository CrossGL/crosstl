"""Round a CUDA or HIP reciprocal to float after binary64 division on Metal."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .integral_types import INTEGER_REPRESENTATIONS
from .lower import RuleInexpressibleError
from .rewrite import call
from .scoped_walk import ScopedWalker

_UNSIGNED = frozenset(
    name for name, layout in INTEGER_REPRESENTATIONS.items() if layout == (64, False)
)
_FLOAT = frozenset({"float", "f32"})
_BUILTINS = ("asfloat", "as_type", "clz", "findMSB", "crosstl_findMSB_uint")


# The uint64 input rounds to a 53-bit significand s in [2^52, 2^53],
# including a possible carry. The reciprocal in binary32 ulps is x = 2^76/s.
# Use a 32-bit divide to approximate x by y = 256 * estimate. Truncating
# the divisor and the quotient puts y within 2^-15 relative error.
#
# One Newton step gives y * (2 - y/x), below x by at most 2^24 * 2^-30.
# Round y/x up in units of 2^-30 to keep the estimate low. Rounding s up
# before that multiplication costs at most another 2^-14 of such a unit.
# The total error is below one, so one remainder correction suffices.
# The subtraction wraps modulo 2^64 and the true remainder fits in 54 bits.
#
# Rounding x to binary64 first puts it exactly halfway between adjacent
# floats whenever |2 * remainder - s| <= s / 2^29. The boundaries count
# as ties too, since the midpoint has an even binary64 significand.
_RECIPROCAL = """
float NAME(uint64_t value) {
    if (value == 0u) return asfloat(0x7f800000u);
    uint top = uint(value >> 32u);
    uint power = top == 0u ? uint(findMSB(uint(value))) : 32u + uint(findMSB(top));
    uint64_t aligned = value << (63u - power);
    uint64_t sig = aligned >> 11u;
    uint tail = uint(aligned) & 2047u;
    if (tail > 1024u || (tail == 1024u && (sig & 1u) != 0u)) sig += 1u;
    uint estimate = 0x80000000u / uint(sig >> 37u);
    uint64_t upper = (sig + 255u) >> 8u;
    uint ratio = uint((upper * estimate + 0x3fffffffu) >> 30u);
    uint result = uint((uint64_t(estimate) * (0x80000000u - ratio)) >> 22u);
    uint64_t residual = uint64_t(0u) - sig * result;
    if (residual >= sig) {
        residual -= sig;
        result += 1u;
    }
    uint64_t twice = residual << 1u;
    uint64_t tie = sig >> 29u;
    if (twice > sig + tie || (twice >= sig - tie && (result & 1u) != 0u)) result += 1u;
    return asfloat(((125u - power) << 23u) + result);
}
"""


class _Reciprocals(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.sites = []

    def unsigned(self, node):
        if not isinstance(node, A.IdentifierNode):
            return False
        declared = self.scope.lookup(node.name)
        return isinstance(declared, A.PrimitiveType) and declared.name in _UNSIGNED

    def visit_declaration(self, node):
        self.check(node, node.initial_value)

    def visit(self, node):
        if isinstance(node, A.AssignmentNode) and node.operator == "=":
            self.check(node, node.value)

    def check(self, node, expr):
        if not isinstance(expr, A.BinaryOpNode) or expr.operator != "/":
            return
        one, divisor = expr.left, expr.right
        if not (
            isinstance(one, A.LiteralNode)
            and isinstance(one.value, float)
            and one.value == 1.0
            and one.get_annotation(A.FLOAT_LITERAL_SUFFIX) is None
        ):
            return
        target = (
            node.var_type
            if isinstance(node, A.VariableNode)
            else self.scope.node_type(node.target)
        )
        if not isinstance(target, A.PrimitiveType) or target.name not in _FLOAT:
            return
        if self.unsigned(divisor) or (
            isinstance(divisor, A.BinaryOpNode)
            and divisor.operator == "*"
            and self.unsigned(divisor.left)
            and self.unsigned(divisor.right)
        ):
            self.sites.append((node, divisor))


def preserve_integer_reciprocals(program, report):
    """C++ divides 1.0 by a uint64 in double, even when storing into a float."""
    if not (
        report.target == "metal"
        and report.source in {"cuda", "hip"}
        and report.may_use(("/",))
        and report.may_use(_UNSIGNED)
        and report.may_use(_FLOAT)
        and isinstance(program, A.ShaderNode)
    ):
        return
    check = _Reciprocals(program)
    check.run_program()
    if not check.sites:
        return
    for name in _BUILTINS:
        if (
            name in check.scope.functions
            or name in check.scope.structs
            or check.scope.is_declared(name)
        ):
            raise RuleInexpressibleError(
                f"the declaration of '{name}' hides a builtin needed for a binary64 reciprocal",
                target="metal",
            )
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    name = _unique("cgl_binary64_reciprocal", taken)
    helper = deepcopy(parsed_function(_RECIPROCAL.replace("NAME", name)))
    for node, divisor in check.sites:
        value = call(name, [divisor])
        if isinstance(node, A.VariableNode):
            node.initial_value = value
        else:
            node.value = node.right = value
    program.functions = [helper, *(program.functions or [])]
