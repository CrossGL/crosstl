"""Lowering: discharge each rule-carrying hub intrinsic as the target's rule table entry says.

``native`` restores the original operation, ``polyfill`` instantiates the CrossGL template from ``POLYFILLS`` with
the operands or calls the helper function from ``HELPERS`` (injected into the program, see :mod:`.helpers`), and
``refuse`` raises :class:`RuleInexpressibleError`. Calls of the intrinsics written in CrossGL
source text are lowered the same way, without an original node to restore.
"""

from __future__ import annotations

import functools

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .assignment_order import VALUE_WRITES_TARGET, source_assignment_order
from .compound_values import (
    CompoundValueHoister,
    identifier_names,
    subscript_path,
)
from .conversions import UNRESOLVED, native_conversion
from .helpers import HelperSet
from .hub_types import call_name
from .libm_binary64 import BINARY64_TARGETS
from .libm_binary64 import FUNCTIONS as BINARY64_FUNCTIONS
from .libm_binary64 import SOFTWARE_TARGETS
from .libm_binary64 import TARGET_FUNCTIONS as BINARY64_TARGET_FUNCTIONS
from .nan_conversions import ORIGIN, lower_conversion
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child
from .rule_table import (
    CONVERSION_SIGNATURES,
    CONVERT_SAT_GENERIC,
    FTOI_NAN_INTRINSICS,
    HELPERS,
    INTRINSIC_FAMILY,
    INTRINSICS,
    LIBM_INTRINSICS,
    POLYFILLS,
    ROUND_AWAY_INTRINSICS,
    target_entry,
)
from .step_values import StepValueHelpers
from .value_effects import ValueEffects


class RuleInexpressibleError(TranslationDiagnostic):
    """The target cannot express an operation rule that the source language defines."""

    code = CODE_PREFIX + "rule-inexpressible"


_STATEMENT_FIELDS = frozenset(
    {"statements", "body", "then_branch", "else_branch", "default_case"}
)

_KIND_NAMES = {
    "f": "floating-point",
    "i": "signed integer",
    "u": "unsigned integer",
    "b": "boolean",
}

# Intrinsics whose helpers take binary32 operands only.
_BINARY32_HELPERS = frozenset(ROUND_AWAY_INTRINSICS) | frozenset(LIBM_INTRINSICS)

# Annotation on the read of the target that rewriting a compound assignment ``t op= v`` as ``t = f(t, v)`` adds.
COMPOUND_TARGET_READ = "cgl_compound_target_read"
# Targets whose generator evaluates the index, the old value and the operand in the order of the source language.
_ORDERING_TARGETS = frozenset({"cuda", "hip"})


class Lowerer:
    def __init__(self, program, target, report):
        self.program = program
        self.target = target
        self.report = report
        # Targets missing all these overloads also need a walk for ordinary built-ins.
        self.needs_binary64_math = target in BINARY64_TARGETS
        self.binary64_helpers = (
            BINARY64_FUNCTIONS
            if self.needs_binary64_math or target in SOFTWARE_TARGETS
            else BINARY64_TARGET_FUNCTIONS.get(target, ())
        )
        self.helpers = HelperSet(program, target, RuleInexpressibleError)
        self.step_values = StepValueHelpers(program, target, RuleInexpressibleError)
        self.compound_values = CompoundValueHoister(program)
        self.effects = ValueEffects(program)
        # Compound assignments that are statements of their own, and the declarations hoisted before them.
        self.statement_compounds = set()
        self.hoisted = {}
        self.function = None

    def run(self):
        self.visit(self.program, None, None)
        self.helpers.inject()
        self.step_values.inject()

    def visit(self, node, parent, field):
        in_block = field in _STATEMENT_FIELDS and not isinstance(parent, A.ForNode)
        expression = getattr(node, "expression", None)
        if in_block and isinstance(node, A.ExpressionStatementNode):
            self.statement_compounds.add(id(expression))
        enclosing = self.function
        if isinstance(node, A.FunctionNode):
            self.function = node
        for slot_field, key in list(child_slots(node)):
            child = get_child(node, slot_field, key)
            replacement = self.visit(child, node, slot_field)
            if replacement is not child:
                set_child(node, slot_field, key, replacement)
        self.function = enclosing
        if (
            isinstance(node, A.ExpressionStatementNode)
            and id(expression) in self.hoisted
        ):
            return A.BlockNode([*self.hoisted.pop(id(expression)), node])
        if isinstance(node, A.FunctionCallNode) and call_name(node) in INTRINSIC_FAMILY:
            return self.lower_call(node)
        statement = node.annotations.get("cgl_rule_statement")
        if statement is not None:
            return self.lower_statement(node, statement, parent, field)
        return node

    # Entries --------------------------------------------------------------------------------------------------
    def entry(self, intrinsic):
        family = INTRINSIC_FAMILY[intrinsic]
        entry = target_entry(family, self.target)
        if entry.kind == "refuse":
            raise RuleInexpressibleError(
                f"{self.report.source or 'the source'} defines the {family} rule for {intrinsic}, and "
                f"{self.target} cannot express it: {entry.reason}",
                target=self.target,
            )
        if entry.configuration:
            self.report.configurations.add(entry.configuration)
        self.report.discharged[entry.kind] = (
            self.report.discharged.get(entry.kind, 0) + 1
        )
        return entry

    def lower_call(self, node):
        intrinsic = call_name(node)
        if intrinsic in CONVERT_SAT_GENERIC:
            reason = node.annotations.get(UNRESOLVED, "was not resolved by annotation")
            raise RuleInexpressibleError(
                f"the conversion {intrinsic} {reason}", target=self.target
            )
        operator, arity = INTRINSICS[intrinsic]
        arguments = list(node.arguments or [])
        if len(arguments) != arity:
            raise RuleInexpressibleError(
                f"{intrinsic} takes {arity} operand(s), got {len(arguments)}",
                target=self.target,
            )
        entry = self.entry(intrinsic)
        if intrinsic in FTOI_NAN_INTRINSICS and ORIGIN in node.annotations:
            return lower_conversion(node, entry.kind, self.helpers)
        if entry.kind == "native":
            if intrinsic in CONVERSION_SIGNATURES:
                result_type = node.annotations.get("cgl_rule_type")
                lanes = result_type.lanes if result_type is not None else 1
                return native_conversion(intrinsic, arguments[0], lanes)
            return _native(node, operator, arguments)
        conversions = node.annotations.get("cgl_rule_convert") or (None,) * arity
        operands = [_convert(a, c) for a, c in zip(arguments, conversions)]
        return self.polyfill(intrinsic, operands, node.annotations.get("cgl_rule_type"))

    def polyfill(self, intrinsic, operands, result_type):
        """The polyfill of ``intrinsic`` over ``operands``: a template instance or a call of an injected helper."""
        if intrinsic not in HELPERS:
            return instantiate(intrinsic, operands)
        if result_type is None:
            raise RuleInexpressibleError(
                f"the operand types of {intrinsic} could not be inferred, so its helper for {self.target} "
                "cannot be chosen",
                target=self.target,
            )
        if intrinsic in _BINARY32_HELPERS and (
            result_type.kind,
            result_type.bits,
        ) != (
            "f",
            32,
        ):
            if (result_type.kind, result_type.bits) == (
                "f",
                64,
            ) and intrinsic in self.binary64_helpers:
                # The binary64 helper of libm_binary64, which lower_binary64_math substitutes after this pass.
                self.needs_binary64_math = True
                return call(intrinsic, operands)
            if self.target == "mojo" and result_type.bits == 64:
                # Mojo's sin and cos take binary64 values, and its round halves to even.
                if intrinsic in LIBM_INTRINSICS:
                    return call(LIBM_INTRINSICS[intrinsic][0], operands)
                if intrinsic in ROUND_AWAY_INTRINSICS:
                    return self.helpers.call(
                        f"{intrinsic}_double", result_type.lanes, operands
                    )
            raise RuleInexpressibleError(
                f"{intrinsic} on a {result_type.bits}-bit {_KIND_NAMES.get(result_type.kind, 'value')} operand has "
                f"no helper for {self.target}: the helper takes binary32 values only",
                target=self.target,
            )
        return self.helpers.call(intrinsic, result_type.lanes, operands)

    def lower_statement(self, node, statement, parent, field):
        entry = self.entry(statement.intrinsic)
        del node.annotations["cgl_rule_statement"]
        if entry.kind == "native":
            return node
        if isinstance(node, A.AssignmentNode):
            return self.lower_compound(node, statement, parent, field)
        return self.lower_step(node, statement, parent, field)

    def index_locals(self, node, target, in_block):
        """Declarations of locals for the indices of ``target``, which reads them instead, when its side effects
        must not be repeated. ``None`` when ``node``, which writes it, has no place for them or the side effects are
        elsewhere. The CUDA and HIP generators evaluate a target once themselves.

        DXC evaluates the subscripts of ``m[a][b]`` from the last to the first, except those of a vector or a matrix,
        so for HLSL there are none either when one subscript can change another. CUDA and HIP evaluate them from the
        first to the last, so this comes before the generators."""
        if self.effects.repeatable(target):
            return []
        subscripts = subscript_path(target)
        if (
            self.report.source == "directx"
            and subscripts is not None
            and self.are_ordered(subscripts)
        ):
            return None
        if self.target in _ORDERING_TARGETS:
            return []
        if subscripts is None or not (in_block or id(node) in self.statement_compounds):
            return None
        return self.compound_values.declare_indices(subscripts)

    def are_ordered(self, subscripts):
        """Whether the order in which the indices of ``subscripts`` are evaluated can matter."""
        indices = [access.index_expr for access in subscripts]
        changing = [index for index in indices if not self.effects.repeatable(index)]
        return len(changing) > 1 or any(
            self.effects.can_change(index, identifier_names(other))
            for index in changing
            for other in indices
            if other is not index
        )

    def lower_compound(self, node, statement, parent, field):
        in_block = field in _STATEMENT_FIELDS and isinstance(
            parent, (A.StatementNode, A.CaseNode)
        )
        indices = self.index_locals(node, node.target, in_block)
        if indices is None:
            raise RuleInexpressibleError(
                f"the compound assignment {node.operator} to an lvalue with side effects cannot be rewritten "
                f"with the {INTRINSIC_FAMILY[statement.intrinsic]} polyfill for {self.target}",
                target=self.target,
            )
        target_first = source_assignment_order(self.report.source).target_first
        target_conversion, value_conversion = statement.conversions
        target_read = clone(node.target)
        # glslang and DXC read the target of a compound assignment after its value; a backend that orders
        # the evaluation of the rewritten operands keeps that read last.
        target_read.annotations[COMPOUND_TARGET_READ] = True
        operand = _convert(node.value, value_conversion)
        declaration = None
        value_type = value_conversion or statement.value_type
        if (
            (in_block or id(node) in self.statement_compounds)
            and value_type is not None
            and (
                self.compound_values.may_write(node.value, node.target, self.function)
                # The side effects of the indices come after the value.
                or (indices and not target_first)
            )
        ):
            if self.target in _ORDERING_TARGETS and target_first:
                node.annotations[VALUE_WRITES_TARGET] = True
            else:
                # The value can write the target, which the rewritten assignment reads after it (see
                # :mod:`.compound_values`).
                declaration, name = self.compound_values.declare(
                    operand, value_type.lanes
                )
                operand = A.IdentifierNode(name)
        value = self.polyfill(
            statement.intrinsic,
            [_convert(target_read, target_conversion), operand],
            statement.result_type,
        )
        value = _convert(value, statement.back_conversion)
        node.operator = "="
        node.value = value
        node.right = value
        declarations = [] if declaration is None else [declaration]
        declarations = (
            [*indices, *declarations] if target_first else [*declarations, *indices]
        )
        if not declarations:
            return node
        if in_block:
            return A.BlockNode([*declarations, node])
        self.hoisted[id(node)] = declarations
        return node

    def lower_step(self, node, statement, parent, field):
        in_statement = isinstance(parent, A.ExpressionStatementNode) or (
            field == "update" and isinstance(parent, A.ForNode)
        )
        in_block = field in _STATEMENT_FIELDS and isinstance(
            parent, (A.StatementNode, A.CaseNode)
        )
        # A step used as a value passes its operand to a helper, which evaluates it once.
        is_value = not (in_statement or in_block)
        indices = [] if is_value else self.index_locals(node, node.operand, in_block)
        if indices is None or (is_value and not is_pure(node.operand)):
            raise RuleInexpressibleError(
                f"the signed {node.op} of an lvalue with side effects cannot be rewritten with wrapping "
                f"arithmetic for {self.target}",
                target=self.target,
            )
        if is_value:
            # A helper call updates the operand in place and yields the operator's value.
            return self.step_values.call(
                statement.intrinsic, node, statement.result_type
            )
        one = A.LiteralNode(1, A.PrimitiveType("int"))
        target_read = clone(node.operand)
        target_read.annotations[COMPOUND_TARGET_READ] = True
        value = self.polyfill(
            statement.intrinsic, [target_read, one], statement.result_type
        )
        assignment = A.AssignmentNode(node.operand, value, "=")
        assignment.source_location = node.source_location
        if in_statement:
            if indices:
                self.hoisted[id(node)] = indices
            return assignment
        assignment = A.ExpressionStatementNode(assignment)
        return A.BlockNode([*indices, assignment]) if indices else assignment


def _native(node, operator, arguments):
    origin = node.annotations.get("cgl_rule_origin")
    if isinstance(origin, A.BinaryOpNode):
        origin.left, origin.right = arguments
        return origin
    if isinstance(origin, A.UnaryOpNode):
        origin.operand = arguments[0]
        return origin
    if operator.isidentifier():
        # A function-call family (round_away, libm): the native entry is the target's own built-in.
        return call(operator, arguments)
    if len(arguments) == 1:
        return A.UnaryOpNode(operator, arguments[0])
    return A.BinaryOpNode(arguments[0], operator, arguments[1])


def _convert(operand, conversion):
    """``operand`` converted to the 32-bit integer type ``conversion`` (``None``: unchanged)."""
    if conversion is None:
        return operand
    scalar, vector = ("uint", "uvec") if conversion.kind == "u" else ("int", "ivec")
    name = scalar if conversion.lanes == 1 else f"{vector}{conversion.lanes}"
    return call(name, [operand])


@functools.lru_cache(maxsize=None)
def template(intrinsic):
    """The parsed expression of a polyfill template; parameters are the identifiers ``x0`` and ``x1``."""
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    arity = INTRINSICS[intrinsic][1]
    parameters = ", ".join(f"int x{index}" for index in range(arity))
    text = (
        "shader __cgl_rule_template {\n"
        f"    int __cgl_template({parameters}) {{ return {POLYFILLS[intrinsic]}; }}\n"
        "}\n"
    )
    program = SOURCE_REGISTRY.get("cgl").parse(text)
    function = program.functions[0]
    (statement,) = function.body.statements
    return statement.value


def instantiate(intrinsic, operands):
    """A fresh copy of the template with ``x0``, ``x1`` replaced by the operands (each used exactly once)."""
    expression = clone(template(intrinsic))
    return _substitute(expression, {f"x{i}": o for i, o in enumerate(operands)})


def _substitute(node, bindings):
    if isinstance(node, A.IdentifierNode) and node.name in bindings:
        return bindings[node.name]
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        replacement = _substitute(child, bindings)
        if replacement is not child:
            set_child(node, field, key, replacement)
    return _fold_unsigned_literal(node)


def _fold_unsigned_literal(node):
    """``asuint(1)`` becomes ``1u``, so wrapped counters read ``asuint(i) + 1u``."""
    if isinstance(node, A.FunctionCallNode) and call_name(node) == "asuint":
        (argument,) = node.arguments
        value = getattr(argument, "value", None)
        if (
            isinstance(argument, A.LiteralNode)
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        ):
            return A.LiteralNode(value, A.PrimitiveType("uint"))
    return node
