"""Explicit rounding of scalar binary32 products in CUDA and HIP sources."""

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ...translator.fused_math import binary32_product_support
from ..common_ast import (
    AssignmentNode,
    BinaryOpNode,
    FunctionNode,
    TernaryOpNode,
    UnaryOpNode,
)
from .arithmetic_types import arithmetic_type, promoted_type
from .keyword_renames import unused_identifier_name
from .record_types import walk
from .reference_parameters import _side_effect_free
from .template_instances import TypeReader, type_aliases


class ProductProfileError(TranslationDiagnostic):
    """A CUDA or HIP product cannot be covered by the requested rounding policy."""

    code = f"{CODE_PREFIX}multiplication-profile-unsupported"


def checked_profile(profile):
    if profile not in (None, "rne-gradual", "rne-flush"):
        raise ProductProfileError(
            "binary32_multiplication_profile must be 'rne-gradual' or 'rne-flush'"
        )
    return profile


def _half_sign(node):
    """The sign bit of the binary32 literal ±0.5f, or None for any other source expression."""
    negative = isinstance(node, UnaryOpNode) and node.op == "-"
    if negative:
        node = node.operand
    if isinstance(node, str) and node.lower() in ("0.5f", ".5f"):
        return 0x80000000 if negative else 0
    return None


def _half_support(name, flush):
    """Halving is an exponent decrement except in the two smallest exponent bins."""
    # In both bins the magnitude word counts units of 2^-149, including
    # the implicit leading one of a normal. An odd count lands on a tie.
    tiny = "sign" if flush else "sign | ((magnitude + ((magnitude >> 1u) & 1u)) >> 1u)"
    return f"""
uint {name}(uint x) {{
    uint sign = x & 2147483648u;
    uint magnitude = x & 2147483647u;
    if (magnitude > 2139095040u) {{ return 2143289344u; }}
    if (magnitude == 2139095040u) {{ return x; }}
    if (magnitude < 16777216u) {{ return {tiny}; }}
    return x - 8388608u;
}}
"""


class ProfiledProducts(TypeReader):
    """Select products after template instantiation and operator overload resolution."""

    def __init__(self, program, names, profile):
        super().__init__(program)
        self.aliases = type_aliases(program)
        self.flush = profile == "rne-flush"
        self.name = unused_identifier_name("crosstl_product_bits", names)
        self.used = False
        self.half_name = unused_identifier_name("crosstl_halve_bits", names)
        self.halves = False
        self.callers = {}
        for function in walk(program):
            if not isinstance(function, FunctionNode):
                continue
            for node in walk(function.body):
                if (isinstance(node, BinaryOpNode) and node.op == "*") or (
                    isinstance(node, AssignmentNode) and node.operator == "*="
                ):
                    self.callers[node] = function

    def result_type(self, node, caller):
        if str(node.name) == "__fmul_rn" and node.name not in self.functions:
            return "float"
        return super().result_type(node, caller)

    def type_of(self, node, caller):
        if getattr(node, "builtin_name", None) in (
            "threadIdx",
            "blockIdx",
            "blockDim",
            "gridDim",
        ) and getattr(node, "component", None):
            return "unsigned int"
        if isinstance(node, TernaryOpNode):
            # Both arms take part in finding the common arithmetic type.
            left = self.type_of(node.true_expr, caller)
            right = self.type_of(node.false_expr, caller)
            return left if left == right else arithmetic_type(left, right)
        return super().type_of(node, caller)

    def expression(self, node, left, right):
        """Return a profiled product or leave an unrelated expression alone."""
        caller = self.callers.get(node)
        if caller is None:
            return None
        a = self.type_of(node.left, caller)
        b = self.type_of(node.right, caller)
        common = arithmetic_type(a, b)
        if common is None:
            if self.operator_result(node, caller) is not None:
                return None
            raise ProductProfileError(
                "Cannot determine the scalar operand types for a profiled product"
            )
        if common != "float":
            return None
        if isinstance(node, AssignmentNode):
            if (
                not isinstance(node.left, str)
                or promoted_type(a) != "float"
                or not _side_effect_free(node.right)
            ):
                raise ProductProfileError(
                    "A profiled *= needs a simple float destination and a side-effect-free operand"
                )
            return f"{left} = {self._product(node, left, right)}"
        return self._product(node, left, right)

    def _product(self, node, left, right):
        for literal, other in ((node.right, left), (node.left, right)):
            sign = _half_sign(literal)
            if sign is not None:
                self.halves = True
                flip = f" ^ {sign}u" if sign else ""
                return f"asfloat({self.half_name}(asuint(float({other})){flip}))"
        return self.call(left, right)

    def call(self, left, right):
        self.used = True
        return f"asfloat({self.name}(asuint(float({left})), asuint(float({right}))))"

    def insert(self, output):
        if not self.used and not self.halves:
            return
        required = {"asfloat", "asuint"}
        if self.used and not self.flush:
            required.add("findMSB")
        if required.intersection(self.functions):
            raise ProductProfileError(
                "A profiled product needs the built-in bit operations"
            )
        if self.used:
            output[1:1] = [binary32_product_support(self.name, flush=self.flush), ""]
        if self.halves:
            output[1:1] = [_half_support(self.half_name, self.flush), ""]
