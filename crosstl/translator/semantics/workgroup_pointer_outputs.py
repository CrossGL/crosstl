"""CUDA helpers returning fixed shared arrays through pointer output arguments.

GLSL, HLSL and logical SPIR-V cannot address an invocation-local pointer to
workgroup storage. When a helper only hands back its own shared arrays, the caller
can assign the addresses itself. A CUDA shared declaration denotes the same storage
on every call in a block, so move it to module scope once per declaration.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    is_generic_pointer_type,
    program_function_nodes,
)
from ..codegen.stage_utils import STAGE_QUALIFIER_NAMES, function_stage_name
from .compute_entry_values import _global_names
from .declaration_scopes import FreshNames, ScopedRenamer
from .hub_types import call_name, type_from_node
from .memory_places import literal_int
from .rewrite import clone, iter_subtree_nodes


def _array(node):
    return (
        isinstance(node, A.VariableNode)
        and "workgroup" in (node.qualifiers or [])
        and node.initial_value is None
        and isinstance(node.var_type, A.ArrayType)
        and (literal_int(node.var_type.size) or 0) > 0
        and type_from_node(node.var_type.element_type) is not None
    )


def _pointed_type(declared):
    if is_generic_pointer_type(declared):
        return type_from_node(declared.generic_args[0])
    return None


def _outputs(function):
    """The writes to pointer parameters, in order, if nothing else is executed."""
    if not (
        function.parameters
        and isinstance(function.body, A.BlockNode)
        and getattr(function.return_type, "name", None) == "void"
    ):
        return None
    params = {}
    for i, p in enumerate(function.parameters):
        if not is_generic_pointer_type(p.param_type):
            return None
        element = _pointed_type(p.param_type.generic_args[0])
        if element is None:
            return None
        params[p.name] = (i, element)

    arrays, writes = {}, []
    for statement in function.body.statements:
        if _array(statement):
            arrays[statement.name] = type_from_node(statement.var_type.element_type)
            continue
        write = getattr(statement, "expression", None)
        if not (
            isinstance(statement, A.ExpressionStatementNode)
            and isinstance(write, A.AssignmentNode)
            and write.operator == "="
            and isinstance(write.target, A.UnaryOpNode)
            and write.target.operator == "*"
            and isinstance(write.target.operand, A.IdentifierNode)
            and write.target.operand.name in params
        ):
            return None
        index, element = params[write.target.operand.name]
        value = write.value
        cast = isinstance(value, A.PointerReinterpretNode)
        base = value.expression if cast else value
        if not isinstance(base, A.IdentifierNode) or base.name not in arrays:
            return None
        pointed = (
            type_from_node(getattr(value.target_type, "pointee_type", None))
            if cast
            else arrays[base.name]
        )
        if pointed != element:
            return None
        writes.append((index, value))
    return writes or None


def _local_arguments(call, function, pointers):
    """Even an unused argument must be a side-effect-free address of a local pointer."""
    return len(call.arguments) == len(function.parameters) and all(
        isinstance(arg, A.UnaryOpNode)
        and arg.operator == "&"
        and isinstance(arg.operand, A.IdentifierNode)
        and pointers.get(arg.operand.name)
        == _pointed_type(param.param_type.generic_args[0])
        for arg, param in zip(call.arguments, function.parameters)
    )


def _callers(program, functions, candidates):
    """Choose only helpers used exclusively by standalone calls with simple outputs."""
    callers = defaultdict(dict)
    allowed = set()
    for function in functions:
        if not isinstance(function.body, A.BlockNode):
            continue
        pointers = {}
        for statement in function.body.statements:
            if isinstance(statement, A.VariableNode):
                pointers[statement.name] = _pointed_type(statement.var_type)
            if not isinstance(statement, A.ExpressionStatementNode):
                continue
            call = statement.expression
            if not isinstance(call, A.FunctionCallNode):
                continue
            name = call_name(call)
            if name in candidates and _local_arguments(
                call, candidates[name][0], pointers
            ):
                allowed.update((id(call), id(call.function)))
                callers[name][id(function)] = function
    # An indirect use, nested call or complex output would still need the original helper.
    for node in iter_subtree_nodes(program):
        if id(node) in allowed:
            continue
        if isinstance(node, A.IdentifierNode):
            callers.pop(node.name, None)
        elif isinstance(node, A.FunctionCallNode):
            callers.pop(call_name(node), None)
    return callers


def _move_arrays(program, function, taken):
    """Give shared declarations fresh names and preserve the scopes of any shadows."""
    body = function.body
    arrays = [s for s in body.statements if _array(s)]
    if not arrays:
        return
    moving = {id(s) for s in arrays}
    ScopedRenamer(taken, lambda node: id(node) in moving).statements(
        body.statements, {}
    )
    body.statements = [s for s in body.statements if id(s) not in moving]
    program.global_variables.extend(arrays)


def pass_workgroup_arrays(program):
    """Expose static array addresses and return the names of the moved arrays."""
    candidates = {}
    for function in program.functions or []:
        writes = _outputs(function)
        if writes and function_stage_name(function) not in STAGE_QUALIFIER_NAMES:
            candidates[function.name] = (function, writes)
    if not candidates:
        return
    functions = list(program_function_nodes(program))
    counts = Counter(f.name for f in functions)
    unique = {name: value for name, value in candidates.items() if counts[name] == 1}
    callers = _callers(program, functions, unique)
    if not callers:
        return
    first = len(program.global_variables)
    taken = FreshNames(program).taken | _global_names(program)
    changed = {}
    for name, users in callers.items():
        _move_arrays(program, unique[name][0], taken)
        changed.update(users)
    program.functions = [f for f in program.functions if f.name not in callers]
    for caller in changed.values():
        # A device helper can also pass its own shared arrays alongside these outputs.
        _move_arrays(program, caller, taken)
        statements = []
        for statement in caller.body.statements:
            call = getattr(statement, "expression", None)
            name = call_name(call)
            if name not in callers:
                statements.append(statement)
                continue
            for index, value in unique[name][1]:
                place = clone(call.arguments[index].operand)
                statements.append(
                    A.ExpressionStatementNode(A.AssignmentNode(place, clone(value)))
                )
        caller.body.statements = statements
    return {array.name for array in program.global_variables[first:]}


def record_shared_arrays(program, arrays, groups):
    """Only count arrays a pointer selects unambiguously (or null, which cannot be dereferenced)."""
    for sources in groups.values():
        if len(set(sources) - {None}) > 1:
            # A dispatch helper can mention every possible alias even when
            # the compiler sees a constant selector and eliminates all but one.
            arrays.difference_update(sources)
    program.annotations["cuda_shared_arrays"] = tuple(sorted(arrays))
