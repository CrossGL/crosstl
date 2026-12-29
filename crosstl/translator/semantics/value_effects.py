"""Whether evaluating the value of an assignment can change what its target reads.

``s[i] = f(i)`` with an ``inout`` parameter stores to a different element depending on whether ``i`` is read before or
after the call (see :mod:`.assignment_order`), so an assignment of this kind has to be written in steps.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.c_reference_parameters import is_output_parameter, output_argument_root
from ..codegen.slang_private_globals import written_global_names
from .hub_types import call_name, is_pure_callee, iter_functions
from .rewrite import is_pure, iter_subtree_nodes
from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = ["ValueEffects", "index_names"]

# Built-in functions that may write any argument: buffer queries, atomics and the rules for calls with outputs.
_WRITING_BUILTINS = (
    "GetDimensions",
    "buffer_dimensions",
    "Interlocked",
    "atomic",
    "cgl_rule_wrap_",
    "cgl_rule_builtin_out_",
)


def index_names(target):
    """The variables that the indices and pointers in ``target`` read."""
    names = set()
    for part in iter_subtree_nodes(target):
        if isinstance(part, A.ArrayAccessNode):
            names |= _names(part.index_expr)
        elif isinstance(part, A.PointerAccessNode):
            names |= _names(part.pointer_expr)
        elif isinstance(part, A.UnaryOpNode) and part.op == "*":
            names |= _names(part.operand)
    return names


def _names(expression):
    return {
        part.name
        for part in iter_subtree_nodes(expression)
        if isinstance(part, A.IdentifierNode)
    }


def _pointed_at(argument):
    """The variable of the argument ``&x``, and any other argument as it is."""
    if isinstance(argument, A.UnaryOpNode) and argument.op == "&":
        return argument.operand
    return argument


class ValueEffects:
    """The writes that expressions of ``program`` can carry out."""

    def __init__(self, program=None):
        self._program = program
        self._functions = None
        self._written_globals = frozenset()

    def repeatable(self, expression) -> bool:
        """Whether evaluating ``expression`` twice is the same as once. A function of the program may have the name
        of a built-in one that :func:`.rewrite.is_pure` trusts."""
        return is_pure(expression) and not any(
            isinstance(part, A.FunctionCallNode) and self._overloads(call_name(part))
            for part in iter_subtree_nodes(expression)
        )

    def can_change(self, value, names) -> bool:
        """Whether evaluating ``value`` can write one of the variables ``names``."""
        return bool(names) and any(
            self._writes(part, names) for part in iter_subtree_nodes(value)
        )

    def _writes(self, node, names):
        """Whether ``node`` itself, apart from its operands, writes one of ``names``."""
        if isinstance(node, A.AssignmentNode):
            return output_argument_root(node.target) in names
        if isinstance(node, A.UnaryOpNode):
            return (
                node.op in ("++", "--") and output_argument_root(node.operand) in names
            )
        if not isinstance(node, A.FunctionCallNode):
            return False
        name = call_name(node)
        overloads = self._overloads(name)
        if not overloads and is_pure_callee(name):
            return False
        if overloads and names & self._written_globals:
            return True
        return any(
            self._is_output(name, overloads, position, argument)
            and output_argument_root(_pointed_at(argument)) in names
            for position, argument in enumerate(node.arguments or [])
        )

    @staticmethod
    def _is_output(name, overloads, position, argument):
        """Whether the function ``name`` may write its ``argument``. A built-in takes the others by value."""
        if _pointed_at(argument) is not argument:
            return True
        if overloads:
            return any(
                position < len(parameters) and is_output_parameter(parameters[position])
                for parameters in overloads
            )
        return name.startswith(_WRITING_BUILTINS) or (
            position in INTRINSIC_OUTPUT_ARGUMENTS.get(name, ())
        )

    def _overloads(self, name):
        """The parameters of each function called ``name`` that the program defines, without generated helpers."""
        if self._functions is None:
            self._collect()
        if name.startswith(("__cgl_", "cgl_rule_")):
            return []
        return self._functions.get(name, [])

    def _collect(self):
        self._functions = {}
        for function in iter_functions(self._program):
            self._functions.setdefault(function.name, []).append(
                getattr(function, "parameters", None) or []
            )
        self._written_globals = written_global_names(self._program)
