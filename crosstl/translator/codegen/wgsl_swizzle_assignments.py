"""Assignments to more than one component of a vector in WGSL output.

WGSL cannot assign to a swizzle such as ``v.zx``, so each component is written by a statement of its own. HLSL
(DirectX documentation, "Per-Component Math Operations"), GLSL 4.60 (section 5.8) and MSL evaluate the right side, and
the object that is assigned to, once before anything is written. So the new value goes into a ``let`` first, except
when a compound assignment applies a scalar that the stores of the components cannot change.
"""

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    ExpressionStatementNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    SwizzleNode,
    UnaryOpNode,
)
from .ast_walk import walk_ast_values

SWIZZLE_COMPONENT_NAMES = {
    **dict(zip("xyzw", "xyzw")),
    **dict(zip("rgba", "xyzw")),
    **dict(zip("stpq", "xyzw")),
}


def generate_swizzle_assignment_statement(generator, node, indent):
    """The statements that write a multi-component swizzle, or ``None`` for any other target."""
    target = getattr(node, "target", None)
    target_info = generator.swizzle_assignment_target_info(target)
    if target_info is None:
        return None
    base, components = target_info
    # WGSL writes one component at a time; GLSL's colour and texture-coordinate names (rgba, stpq) name the
    # same components as xyzw, and WGSL has no stpq names.
    if any(component not in SWIZZLE_COMPONENT_NAMES for component in components):
        return None
    components = [SWIZZLE_COMPONENT_NAMES[component] for component in components]
    if not generator.assignable_swizzle_components(components):
        return None

    pad = "    " * indent
    lines = []
    target_type = generator.expression_type(target)
    base_node = swizzle_object(target)
    if not generator.is_repeatable_matrix_operand(base_node):
        # Every component store names the object, so an object whose index has side effects is found once.
        base_node, base = bind_reference(generator, base_node, base, lines, pad)
        target = MemberAccessNode(base_node, "".join(components))

    compound = node.operator != "="
    if compound and stays_scalar(generator, node.value, base_node):
        value = generator.generate_expression_for_target(
            node.value, target_type, splat_scalars=False
        )
        lines.extend(
            f"{pad}{base}.{component} {node.operator} {value};"
            for component in components
        )
        return "\n".join(lines)

    value_node = (
        BinaryOpNode(target, node.operator[:-1], node.value) if compound else node.value
    )
    value = generator.generate_expression_for_target(value_node, target_type)
    temp_name = generator.declare_synthetic_local_identifier(
        f"{generator.swizzle_base_name(base)}_{''.join(components)}"
    )
    lines.append(
        f"{pad}let {temp_name}: {generator.type_name_string(target_type)} = {value};"
    )
    for index, component in enumerate(components):
        rhs = generator.swizzle_assignment_value_component(
            temp_name, target_type, index, len(components)
        )
        lines.append(f"{pad}{base}.{component} = {rhs};")
    return "\n".join(lines)


def assigns_several_components(item):
    """Whether a loop header's item assigns to a target spelled like a swizzle, before the types are known."""
    if isinstance(item, ExpressionStatementNode):
        item = item.expression
    if isinstance(item, AssignmentNode):
        target = item.target
    elif isinstance(item, UnaryOpNode) and item.operator in ("++", "--"):
        target = item.operand
    else:
        return False
    if isinstance(target, SwizzleNode):
        return len(target.components) > 1
    return (
        isinstance(target, MemberAccessNode)
        and 1 < len(target.member) <= 4
        and any(set(target.member) <= set(names) for names in ("xyzw", "rgba", "stpq"))
    )


def swizzle_object(target):
    return target.vector_expr if isinstance(target, SwizzleNode) else target.object_expr


def bind_reference(generator, base_node, base, lines, pad):
    """Take a pointer to the assigned object, and return the node and the text that read through it."""
    base_type = generator.expression_type(base_node)
    name = generator.declare_synthetic_local_identifier(
        f"{generator.swizzle_base_name(base)}_ref"
    )
    lines.append(f"{pad}let {name} = &{base};")
    dereference = f"(*{name})"
    generator._identifier_alias_scopes[-1][name] = dereference
    generator.register_value_type(name, base_type)
    return IdentifierNode(name), dereference


def stays_scalar(generator, value, base_node):
    """Whether every component store can apply ``value`` again: a scalar that they do not change.

    A store changes only the assigned object, so a scalar that calls no function and does not name the object's
    variable has the same value for each of them.
    """
    if generator.scalar_type_name(generator.expression_type(value)) is None:
        return False
    root = base_node
    while not isinstance(root, IdentifierNode):
        root = getattr(root, "object_expr", None) or getattr(root, "array_expr", None)
        if root is None:
            return False
    return not any(
        isinstance(part, FunctionCallNode)
        or (isinstance(part, IdentifierNode) and part.name == root.name)
        for part in walk_ast_values(value)
    )
