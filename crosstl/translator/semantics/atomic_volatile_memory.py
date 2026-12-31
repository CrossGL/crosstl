"""``volatile`` where it says nothing: on buffers that only atomic operations reach, and on a function's own values.

OpenCL C 1.2 declares the operand of its atomic functions ``volatile __global uint*``, so its programs write the
qualifier wherever a buffer counts something. It keeps a compiler from merging or leaving out plain reads and writes.
An atomic operation is never merged or left out for another thread's sake, so without a plain access the qualifier
says nothing. HLSL has none for a buffer, and the atomic functions of CUDA take no pointer with it.
:func:`drop_atomic_volatile` removes it there and leaves it on every other buffer.

Nothing else can read or write a parameter by value or a local of a function. C++ and Metal programs still write
``volatile T x``, to keep their compiler from reordering arithmetic. GLSL has no such parameter and OpenCL C output no
such local, so :func:`drop_value_volatile` removes the qualifier.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes
from ..codegen.memory_qualifier_names import memory_qualifier_name
from .hub_types import call_name, iter_functions, iter_structs, type_from_node
from .rewrite import child_slots, clone, get_child
from .type_aliases import resolve_program_alias_types

__all__ = [
    "drop_atomic_volatile",
    "drop_value_volatile",
    "is_only_indexed",
    "is_volatile_number",
]

# CUDA and HIP output takes the qualifier away in each atomic call. The atomic functions of Metal and OpenCL C take it.
_KEEPS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "metal", "opencl"})
_VOLATILE = "volatile"
_CROSSGL = frozenset({"", "cgl", "crossgl"})
_METAL = frozenset({"crossgl", "metal"})
# Parameters by reference, and memory that other threads reach.
_SHARED = frozenset(
    {"out", "inout", "threadgroup", "groupshared", "shared", "workgroup"}
    | {"device", "constant"}
)


def _is_volatile(value) -> bool:
    if isinstance(value, A.AttributeNode):
        return str(value.name).lower() == _VOLATILE
    return memory_qualifier_name(value) == _VOLATILE


def _holders(declaration):
    """The lists of qualifiers and attributes that may name the buffer ``declaration`` volatile."""
    kind = getattr(declaration, "var_type", None) or getattr(
        declaration, "param_type", None
    )
    nodes = [declaration]
    while kind is not None:
        nodes.append(kind)
        kind = getattr(kind, "element_type", None)
    for node in nodes:
        for field in ("attributes", "qualifiers", "resource_qualifiers"):
            values = getattr(node, field, None)
            if isinstance(values, list) and any(map(_is_volatile, values)):
                yield values


def _atomic_parameters(functions):
    """Function name -> the numbers of its parameters that only atomic operations reach."""
    names = {}
    for function in functions:
        # Every parameter, until a plain use shows. Functions of one name share those that all have.
        numbers = set(range(len(function.parameters or [])))
        name = str(function.name)
        names[name] = names[name] & numbers if name in names else numbers
    while True:
        before = sum(map(len, names.values()))
        for function in functions:
            if isinstance(function.body, A.ASTNode):
                plain = _plain_names(function.body, names)
                names[str(function.name)] -= {
                    number
                    for number, parameter in enumerate(function.parameters or [])
                    if parameter.name in plain
                }
        if before == sum(map(len, names.values())):
            return names


def _plain_names(root, parameters):
    """The names under ``root`` that stand anywhere but as the memory of an atomic operation.

    ``parameters`` gives the arguments of the program's functions that only atomic operations reach.
    """
    found, pending = set(), [root]
    while pending:
        node = pending.pop()
        if isinstance(node, A.IdentifierNode):
            found.add(node.name)
        memory = []
        if isinstance(node, A.FunctionCallNode) and node.arguments:
            name = str(call_name(node) or "")
            if name in parameters:
                memory = [
                    argument
                    for number, argument in enumerate(node.arguments)
                    if number in parameters[name]
                ]
            elif name.startswith(("atomic", "Interlocked")):
                memory = node.arguments[:1]
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if not any(child is argument for argument in memory):
                pending.append(child)
                continue
            while True:
                if isinstance(child, A.UnaryOpNode) and child.operator in ("&", "*"):
                    child = child.operand
                elif isinstance(child, A.BinaryOpNode) and child.operator in "+-":
                    pending.append(child.right)
                    child = child.left
                elif isinstance(child, A.ArrayAccessNode):
                    pending.append(child.index_expr)
                    child = child.array_expr
                elif isinstance(child, A.MemberAccessNode):
                    child = child.object_expr
                else:
                    break
            if not isinstance(child, A.IdentifierNode):
                pending.append(child)
    return found


def is_only_indexed(root, name) -> bool:
    """Whether each use of the buffer ``name`` under ``root`` selects an element, so that no pointer to it is made."""
    pending = [root]
    while pending:
        node = pending.pop()
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            indexed = isinstance(node, A.ArrayAccessNode) and child is node.array_expr
            if (
                isinstance(child, A.IdentifierNode)
                and child.name == name
                and not indexed
            ):
                return False
            pending.append(child)
    return True


def drop_atomic_volatile(program, target) -> None:
    """Remove ``volatile`` from the buffers of ``program`` that only atomic operations reach."""
    if str(target or "").lower() in _KEEPS or not isinstance(program, A.ShaderNode):
        return
    functions = list(iter_functions(program))
    if not any(
        True
        for owner in (program, *functions)
        for declaration in (
            getattr(owner, "global_variables", None)
            or getattr(owner, "parameters", None)
            or []
        )
        for _values in _holders(declaration)
    ):
        return
    parameters = _atomic_parameters(functions)
    scopes = [(program.global_variables or [], functions)]
    scopes += [(function.parameters or [], [function]) for function in functions]
    for declarations, users in scopes:
        for declaration in declarations:
            holders = list(_holders(declaration))
            if not holders or any(
                declaration.name in _plain_names(function.body, parameters)
                for function in users
                if isinstance(function.body, A.ASTNode)
            ):
                continue
            for values in holders:
                values[:] = [value for value in values if not _is_volatile(value)]


def is_volatile_number(declaration, kind) -> bool:
    """Whether ``declaration`` of the type ``kind`` is a volatile scalar."""
    number = type_from_node(kind)
    return (
        number is not None
        and number.lanes == 1
        and any(_is_volatile(name) for held in _holders(declaration) for name in held)
    )


def drop_value_volatile(program, target, source="") -> None:
    """Remove ``volatile`` from the values that the functions of ``program`` hold themselves.

    Metal output of a Metal program keeps it on scalars, where it keeps Apple's compiler from optimizing.
    """
    keeps = _METAL.issuperset(
        {str(target or "").lower(), str(source or "crossgl").lower()}
    )
    if str(target or "").lower() in _CROSSGL or not isinstance(program, A.ShaderNode):
        return
    structures = {structure.name for structure in iter_structs(program)}
    aliases = resolve_program_alias_types(program) if keeps else {}
    entries = {id(stage.entry_point) for stage in (program.stages or {}).values()}
    for function in iter_functions(program):
        generic = {
            getattr(parameter, "name", parameter)
            for parameter in function.generic_params or []
        }
        # The parameters of an entry point are its inputs and resources.
        values = [] if id(function) in entries else [*(function.parameters or [])]
        if isinstance(function.body, A.BlockNode):
            values += function_body_nodes(function)
        for value in values:
            if not isinstance(value, (A.ParameterNode, A.VariableNode)):
                continue
            field = "param_type" if isinstance(value, A.ParameterNode) else "var_type"
            kind = getattr(value, field, None)
            aliased = aliases.get(getattr(kind, "name", None))
            if is_volatile_number(value, aliased):
                # The generator reads the type of the declaration, not what its name stands for.
                kind = clone(aliased)
                setattr(value, field, kind)
            if not _is_value_type(kind, structures | generic) or _SHARED.intersection(
                value.qualifiers or []
            ):
                continue
            if keeps and (
                getattr(kind, "name", None) in generic
                or is_volatile_number(value, kind)
            ):
                continue
            for held in list(_holders(value)):
                held[:] = [name for name in held if not _is_volatile(name)]


def _is_value_type(kind, names):
    if isinstance(kind, A.ArrayType):
        # An array without a size is a buffer or a pointer.
        return kind.size is not None and _is_value_type(kind.element_type, names)
    return isinstance(kind, (A.PrimitiveType, A.VectorType, A.MatrixType)) or (
        isinstance(kind, A.NamedType) and kind.name in names
    )
