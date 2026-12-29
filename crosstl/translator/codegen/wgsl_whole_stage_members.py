"""Whole array members of WGSL stage structures, which hold one ``@location`` field per element.

WGSL has no array inputs or outputs, so ``float2 uv[2] : TEXCOORD0`` of a stage structure is the fields ``uv_0`` and
``uv_1`` (:mod:`.wgsl_resource_arrays`). A read of all of ``o.uv`` builds the array from them, an assignment writes
them one by one, and a value constructor of the structure goes through a function with the members as the source
declares them: ``crosstl_make_O(at, uv)`` returns ``O(at, uv[0], uv[1])``.
"""

from ..ast import ArrayAccessNode, LiteralNode, MemberAccessNode
from .wgsl_clip_distances import scalar_clip_distance_value

__all__ = [
    "whole_stage_array",
    "whole_stage_array_assignment",
    "whole_stage_array_value",
    "wgsl_stage_structure_helpers",
    "wgsl_stage_structure_value",
]


def whole_stage_array(codegen, expr):
    """What :meth:`stage_interface_array_access` gives for an element of ``expr``, when that is such a member."""
    if not isinstance(expr, MemberAccessNode):
        return None
    return codegen.stage_interface_array_access(
        ArrayAccessNode(expr, LiteralNode(0, None))
    )


def _fields(codegen, access, purpose):
    # Each field names the structure again.
    codegen.require_repeatable_matrix_operands(purpose, (access["object_expr"],))
    return [
        codegen.stage_interface_array_access_field(access, index)
        for index in range(access["size"])
    ]


def _array_type(access):
    return f"array<{access['element_type_name']}, {access['size']}>"


def whole_stage_array_value(codegen, expr):
    """``array<T, N>(o.uv_0, o.uv_1)`` for ``o.uv``, else ``None``."""
    access = whole_stage_array(codegen, expr)
    if access is None:
        return None
    fields = _fields(codegen, access, "a read of a split stage-interface array")
    return f"{_array_type(access)}({', '.join(fields)})"


def whole_stage_array_assignment(codegen, node, indent):
    """The statements of ``o.uv = value``, else ``None``."""
    access = whole_stage_array(codegen, node.target)
    if access is None:
        return None
    pad = "    " * indent
    fields = _fields(codegen, access, "assignment to a split stage-interface member")
    value = codegen.generate_expression_for_target(
        node.value, codegen.expression_type(node.target)
    )
    name = codegen.declare_synthetic_local_identifier(
        codegen.swizzle_base_name(access["member_name"])
    )
    lines = [f"{pad}let {name}: {_array_type(access)} = {value};"]
    lines += [f"{pad}{field} = {name}[{i}];" for i, field in enumerate(fields)]
    return "\n".join(lines)


def _members(codegen, struct_name):
    """``[(name, type, number of fields or None)]`` of the members; ``None`` for one that is a single field."""
    struct = codegen._structs_by_name.get(struct_name)
    members = []
    for member in getattr(struct, "members", None) or []:
        if hasattr(member, "member_type"):
            name = member.name
            array = codegen.stage_interface_array_member_info(struct_name, name)
            matrix = codegen.stage_interface_matrix_member_info(struct_name, name)
            size = array["size"] if array else matrix["columns"] if matrix else None
            members.append((name, member.member_type, size))
    return members


def wgsl_stage_structure_value(codegen, struct_name, type_name, arguments):
    """``type_name(...)`` with a rendered argument, or ``None`` for zero, for each member that the source declares."""
    values, split = [], False
    for (name, member_type, size), argument in zip(
        _members(codegen, struct_name), arguments
    ):
        if argument is not None:
            argument = scalar_clip_distance_value(codegen, struct_name, name, argument)
        elif (struct_name, name) in codegen._scalar_clip_distance_members:
            argument = "array<f32, 1>()"
        else:
            argument = f"{codegen.type_name_string(member_type)}()"
        values.append(argument)
        split = split or size is not None
    function = type_name
    if split:
        function = codegen.safe_wgsl_identifier(f"crosstl_make_{type_name}")
        codegen._stage_structure_helpers[function] = (struct_name, type_name)
    return f"{function}({', '.join(values)})"


def wgsl_stage_structure_helpers(codegen):
    """The functions that the calls of :func:`wgsl_stage_structure_value` use."""
    functions = []
    for function, (struct_name, type_name) in codegen._stage_structure_helpers.items():
        parameters, values = [], []
        for index, (name, member_type, size) in enumerate(
            _members(codegen, struct_name)
        ):
            clip = (struct_name, name) in codegen._scalar_clip_distance_members
            text = "array<f32, 1>" if clip else codegen.type_name_string(member_type)
            parameters.append(f"m{index}: {text}")
            values += (
                [f"m{index}"]
                if size is None
                else [f"m{index}[{part}]" for part in range(size)]
            )
        functions.append(
            f"fn {function}({', '.join(parameters)}) -> {type_name} {{\n"
            f"    return {type_name}({', '.join(values)});\n}}"
        )
    return "\n\n".join(functions)
