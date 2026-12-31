"""Stores to one element of an array member of a mesh stage's output, ``verts[i].clip[1] = d``.

SPIR-V and GLSL write a mesh stage's outputs through one array for each member of the output structure, so the store
goes to that member's array at the index of the vertex or primitive and then at the index of the element.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["glsl_mesh_element_target", "store_spirv_mesh_element"]


def _member_of(target):
    """The member access whose element ``target`` is, or ``None``."""
    if not isinstance(target, A.ArrayAccessNode):
        return None
    member = target.array_expr
    return member if isinstance(member, A.MemberAccessNode) else None


def glsl_mesh_element_target(codegen, target):
    """The GLSL text of the element ``target`` of a mesh output, or ``None`` for any other target."""
    member = _member_of(target)
    if member is None:
        return None
    array = codegen.mesh_output_assignment_target(member)
    if array is None:
        return None
    return f"{array}[{codegen.generate_expression(target.index_expr)}]"


def store_spirv_mesh_element(codegen, target, value_expr) -> bool:
    """Write the assignment of ``value_expr`` where ``target`` is an element of a mesh output; else ``False``."""
    access = codegen.mesh_output_member_access_info(_member_of(target))
    if access is None:
        return False
    info, index_expr, name = access
    member = info["members"].get(name)
    if member is None:
        codegen.refuse_lowering(
            f"SPIR-V mesh output {info['name']} has no member {name}"
        )
        return True
    array = codegen.array_type_info_from_type(member["type"])
    if array is None:
        return False
    element = array[0]
    literal_index = codegen.literal_int_argument(index_expr)
    variable = codegen.ensure_mesh_member_output_variable(
        info, name, member["type"], member.get("semantic"), literal_index
    )
    indices = [
        codegen.process_expression(index) for index in (index_expr, target.index_expr)
    ]
    value = codegen.process_expression_with_expected_type(
        value_expr, element.type.base_type
    )
    if variable is None or value is None or None in indices:
        codegen.refuse_lowering(f"the store to an element of mesh output '{name}'")
        return True
    pointer = codegen.access_chain(
        variable, indices, codegen.register_pointer_type(element, "Output")
    )
    codegen.variable_value_types[pointer.id] = element
    codegen.store_to_variable(pointer, codegen.convert_value_to_type(value, element))
    return True
