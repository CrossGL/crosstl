"""Explicit rounding of scalar binary32 products in CUDA and HIP sources."""

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ...translator.fused_math import binary32_product_support
from ..common_ast import AssignmentNode, BinaryOpNode, FunctionNode, TernaryOpNode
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


class ProfiledProducts(TypeReader):
    """Select products after template instantiation and operator overload resolution."""

    def __init__(self, program, names, profile):
        super().__init__(program)
        self.aliases = type_aliases(program)
        self.flush = profile == "rne-flush"
        self.name = unused_identifier_name("crosstl_product_bits", names)
        self.used = False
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
            return f"{left} = {self.call(left, right)}"
        return self.call(left, right)

    def call(self, left, right):
        self.used = True
        return f"asfloat({self.name}(asuint(float({left})), asuint(float({right}))))"

    def insert(self, output):
        if not self.used:
            return
        required = {"asfloat", "asuint"}
        if not self.flush:
            required.add("findMSB")
        if required.intersection(self.functions):
            raise ProductProfileError(
                "A profiled product needs the built-in bit operations"
            )
        output[1:1] = [binary32_product_support(self.name, flush=self.flush), ""]
