"""Values that one invocation shares with its workgroup behind a barrier, for WGSL.

One thread computes a value and the others read it from threadgroup memory, as in PyTorch's grouped matrix product::

    if (tid == 0) { info[0] = search(offsets); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rows = info[0];

Every thread reads the same value then, and the kernel may let it steer a loop around the next barrier. WGSL takes a
plain read of workgroup memory for a value that may differ and rejects such a loop (WGSL section 15.2, "Uniformity").
:func:`load_shared_values_uniformly` writes the reads that directly follow a barrier, of a variable or of an element
with a constant index, as ``workgroupUniformLoad``. No invocation may write what the others read there, so the barriers
that the function brings with it change nothing.
"""

from __future__ import annotations

from .. import ast as A
from .exits_before_barriers import _BARRIERS, _nodes, _statements
from .hub_types import call_name, iter_functions, type_from_node
from .memory_places import literal_int
from .rewrite import call, get_child, set_child
from .scoped_walk import program_stages
from .workgroup_uniform_load import FUNCTION

__all__ = ["load_shared_values_uniformly"]

_SHARED = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})


def _module_variables(program):
    declarations = list(getattr(program, "global_variables", None) or [])
    for stage in program_stages(program):
        declarations.extend(getattr(stage, "local_variables", None) or [])
    return declarations


def _shared_values(declarations):
    """Name -> whether it is an array, of the workgroup variables in ``declarations`` that hold numbers."""
    names = {}
    for declaration in declarations:
        held = declaration.var_type
        is_array = isinstance(held, A.ArrayType)
        if _SHARED & {str(q) for q in declaration.qualifiers or []} and type_from_node(
            held.element_type if is_array else held
        ):
            names[declaration.name] = is_array
    return names


def _is_barrier(statement):
    expression = getattr(statement, "expression", None)
    return isinstance(expression, A.FunctionCallNode) and (
        call_name(expression) in _BARRIERS
    )


def _value_slot(statement):
    """``(node, field)`` of the value that a declaration or a plain assignment stores, or ``None``."""
    if isinstance(statement, A.VariableNode):
        return statement, "initial_value"
    node = getattr(statement, "expression", statement)
    if isinstance(node, A.AssignmentNode) and node.operator == "=":
        return node, "value"
    return None


def _conversion_slot(value):
    """Where the operand of the conversion ``value`` is, or ``None`` for another expression."""
    if isinstance(value, A.CastNode):
        return "expression", None
    if isinstance(value, A.FunctionCallNode) and len(value.arguments) == 1:
        name = call_name(value)
        if name and type_from_node(A.NamedType(name)) is not None:
            return "arguments", 0
    return None


def _load(value, shared):
    """``value`` as a uniform load where it reads a shared variable as a whole or at a constant index."""
    conversion = _conversion_slot(value)
    if conversion is not None:
        inner = _load(get_child(value, *conversion), shared)
        if inner is not None:
            set_child(value, *conversion, inner)
        return inner and value
    element = isinstance(value, A.ArrayAccessNode)
    root = value.array_expr if element else value
    if not isinstance(root, A.IdentifierNode) or shared.get(root.name) is not element:
        return None
    if element and literal_int(value.index_expr) is None:
        return None
    return call(FUNCTION, [value])


def _rewrite(statements, shared):
    behind = False
    for statement in statements:
        if _is_barrier(statement):
            behind = True
            continue
        if not behind:
            continue
        slot = _value_slot(statement)
        value = getattr(slot[0], slot[1], None) if slot else None
        load = _load(value, shared) if value is not None else None
        behind = load is not None
        if behind and load is not value:
            set_child(*slot, None, load)


def load_shared_values_uniformly(program, target) -> None:
    """Read the workgroup memory behind the barriers of ``program`` with ``workgroupUniformLoad`` in WGSL."""
    if target != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    shared = _shared_values(_module_variables(program))
    for function in iter_functions(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        nodes = list(_nodes(function.body))
        hidden = {parameter.name for parameter in function.parameters or []}
        local = [node for node in nodes if isinstance(node, A.VariableNode)]
        hidden |= {variable.name for variable in local}
        visible = {name: kind for name, kind in shared.items() if name not in hidden}
        visible.update(_shared_values(local))
        for node in nodes:
            if visible and isinstance(node, A.BlockNode):
                _rewrite(_statements(node), visible)
