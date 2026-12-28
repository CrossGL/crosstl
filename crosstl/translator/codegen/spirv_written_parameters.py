"""Function storage for by-value parameters that the body writes.

A CrossGL by-value parameter is a local variable of its function that starts with the argument's value, while an
``OpFunctionParameter`` result never changes. A parameter the body writes therefore needs a ``Function`` variable,
and that variable has to hold the argument from the entry of the function on: a loop condition reads the parameter
before the statement that writes it, and a write inside one branch reaches the code after the branch.
"""

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    UnaryOpNode,
)
from .ast_walk import walk_ast_values

__all__ = ["output_arguments", "store_written_value_parameters", "written_names"]

_WRITING_UNARY_OPERATORS = frozenset({"++", "--", "&"})
# Built-in functions that store a result in the argument at these positions.
_BUILTIN_OUTPUT_ARGUMENTS = {
    "modf": (1,),
    "frexp": (1,),
    "sincos": (1, 2),
    "uaddCarry": (2,),
    "usubBorrow": (2,),
    "umulExtended": (2, 3),
    "imulExtended": (2, 3),
}

# Buffer queries and Direct3D atomics return sizes and previous values through their arguments, as methods too.
_OUTPUT_BUILTIN_PREFIXES = ("GetDimensions", "buffer_dimensions", "Interlocked")


def _root_name(expression):
    while True:
        if isinstance(expression, MemberAccessNode):
            expression = expression.object_expr
        elif isinstance(expression, ArrayAccessNode):
            expression = expression.array_expr
        elif isinstance(expression, IdentifierNode):
            return expression.name
        else:
            return expression if isinstance(expression, str) else None


def output_arguments(codegen, call):
    """The arguments of ``call`` that the callee may write."""
    arguments = list(getattr(call, "arguments", None) or [])
    callee = getattr(call, "function", None)
    if isinstance(callee, MemberAccessNode):
        name, candidates = callee.member, ()
    else:
        name = codegen.function_call_name(call)
        candidates = codegen.function_nodes_by_name.get(name) or ()
    if candidates:
        positions = {
            index
            for candidate in candidates
            for index, parameter in enumerate(codegen.function_parameters(candidate))
            if codegen.function_parameter_is_reference_like(parameter)
        }
    elif str(name).startswith(_OUTPUT_BUILTIN_PREFIXES):
        return arguments
    else:
        positions = _BUILTIN_OUTPUT_ARGUMENTS.get(name, ())
    return [arguments[index] for index in positions if index < len(arguments)]


def written_names(codegen, body):
    """Names of the variables that ``body`` writes, directly or through an output argument."""
    written = set()
    for node in walk_ast_values(body):
        if isinstance(node, AssignmentNode):
            written.add(_root_name(node.target))
        elif isinstance(node, UnaryOpNode):
            if str(node.operator) in _WRITING_UNARY_OPERATORS:
                written.add(_root_name(node.operand))
        elif isinstance(node, FunctionCallNode):
            written.update(
                _root_name(argument) for argument in output_arguments(codegen, node)
            )
    written.discard(None)
    return written


def store_written_value_parameters(codegen, function_node, names):
    """Move the by-value parameters in ``names`` that ``function_node`` writes into ``Function`` variables."""
    written = written_names(codegen, getattr(function_node, "body", None))
    for name in names:
        value = codegen.local_variables.get(name)
        if name in written and value is not None and not value.type.storage_class:
            variable = codegen.ensure_assignable_pointer_for_name(name)
            # The store stays here, where the call starts: a call in a loop gives the parameter its value every time.
            codegen.value_copies.pop(variable.id, None)
