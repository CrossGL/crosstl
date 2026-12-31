"""Immutable module-scope variables as SPIR-V constants.

MSL program-scope variables in the ``constant`` address space must be initialized and cannot be written (MSL 4.1
section 4.2), and HLSL ``static const`` and GLSL ``const`` globals cannot be written either. Shared headers use them
for sizes and factors: ``constant uint Width = 4; constant uint Total = Width * 3;``. The SPIR-V generator declared
each as a ``Private`` variable with an initializer. A later initializer that names one then loaded it with ``OpLoad``
at module scope, which ``spirv-val`` rejects ("Load must appear in a block").

:func:`module_constant` makes such a variable a named constant instead, when its initializer folds to a constant
instruction and its type is a scalar, vector or matrix. References then use the constant, and later initializers fold
through it as they do through ``const`` declarations. Arrays and structures stay variables, because a dynamic index
needs a variable to point into. A later initializer that names one takes its constant
(:func:`module_constant_value`): ``constant Light table[2] = {first, {...}};``.
"""

from __future__ import annotations

from ..ast import ArrayAccessNode, IdentifierNode, MemberAccessNode
from .spirv_constant_folding import (
    spirv_fold_scalar,
    spirv_matrix_shape,
    spirv_scalar_kind,
    spirv_vector_shape,
)
from .spirv_values import SpirvId

__all__ = ["module_constant", "module_constant_value"]

_IMMUTABLE = frozenset({"const", "constant"})


def _is_immutable(node) -> bool:
    qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", None) or []}
    return bool(qualifiers & _IMMUTABLE)


def _is_value_type(generator, var_type) -> bool:
    return (
        spirv_scalar_kind(generator, var_type.type.base_type) is not None
        or spirv_vector_shape(generator, var_type) is not None
        or spirv_matrix_shape(generator, var_type) is not None
    )


def module_constant(generator, node, var_type, initializer):
    """Register ``node`` as a named constant and return its id, or ``None`` to keep it a variable."""
    if initializer is None or not _is_immutable(node):
        return None
    if not generator.is_constant_instruction(initializer):
        return None
    if not _is_value_type(generator, var_type):
        generator.module_constant_values[node.name] = initializer
        return None
    generator.emit_named_constant_debug_name(node.name, initializer)
    generator.named_constants[node.name] = initializer
    value = generator.constant_values_by_id.get(initializer.id)
    if isinstance(value, (bool, int, float)):
        generator.literal_scalar_constants[node.name] = value
    return initializer


def module_constant_value(generator, expr):
    """The array or structure constant that an initializer at module scope reads from another one, or ``None``.

    ``expr`` names a variable of the module, or an element or member of one, as ``table[1]`` does.
    """
    if generator.current_function_name is not None:
        return None
    found = _constant_of(generator, expr)
    if found is None or _is_value_type(generator, generator.value_types[found.id]):
        return None  # A value is folded, with the conversion that its place asks for.
    return found


def _constant_of(generator, expr):
    if isinstance(expr, IdentifierNode):
        return generator.module_constant_values.get(expr.name)
    if isinstance(expr, ArrayAccessNode):
        index = spirv_fold_scalar(generator, expr.index_expr, "int")
        parts = _parts(generator, expr.array_expr) if index is not None else ()
        return parts[index.value] if index and 0 <= index.value < len(parts) else None
    if isinstance(expr, MemberAccessNode):
        whole = _constant_of(generator, expr.object_expr)
        value_type = generator.value_types.get(whole.id) if whole is not None else None
        base_type = getattr(getattr(value_type, "type", None), "base_type", None)
        members = generator.current_struct_members.get(base_type) or ()
        for part, (_member_type, name) in zip(
            _parts(generator, expr.object_expr), members
        ):
            if name == expr.member:
                return part
    return None


def _parts(generator, expr):
    """The constants of the elements or members of the array or structure that ``expr`` reads."""
    whole = _constant_of(generator, expr)
    if whole is None:
        return ()
    for (_type_key, part_ids), registered in generator.composite_constants.items():
        if registered.id == whole.id:
            return [
                SpirvId(part_id, generator.value_types[part_id].type)
                for part_id in part_ids
            ]
    return ()
