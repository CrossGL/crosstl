"""Values stored into a stage output structure that GLSL declares as separate outputs.

GLSL has no output structure for vertex and fragment entry points: each member of the CrossGL entry's return
structure becomes its own ``out`` variable or built-in, and a local of that structure type is not declared at all,
its member accesses naming those outputs instead. A local that the entry also uses as a whole, as in ``fill(o)`` or
``o = make(p)``, and one of several such locals stay ordinary structures, whose members are copied to the outputs where
the entry returns (:func:`splittable_stage_output_locals`). A value given to the whole local, ``VSOutput o = VSOutput(...)``
or ``o = VSOutput(...)``, must therefore be stored member by member. Generators used to drop the declaration's
initializer, so outputs the source wrote through the constructor were left undefined.

:func:`render_flattened_stage_output_store` writes the constructor's arguments to the members' outputs in member
order. Every argument is generated before the first store only when no argument reads a flattened local, so a
value that reads the outputs it replaces is refused rather than reordered, as is any value that is not a
constructor of the output structure.
"""

from __future__ import annotations

from ..ast import (
    AssignmentNode,
    IdentifierNode,
    MemberAccessNode,
    ReturnNode,
    VariableNode,
)
from ..refusals import OpenGLRefusal
from .glsl_stage_builtin_members import note_builtin_store

__all__ = [
    "builtin_output_value",
    "flattened_stage_output_assignment",
    "refuse_unwritten_entry_return",
    "render_flattened_stage_output_store",
    "render_stage_struct_value_return",
    "stage_outputs_used_whole",
]


# GLSL built-in outputs declared with a signed type whatever the CrossGL member naming them holds: GLSL 4.60
# section 7.1.2 declares ``out int gl_SampleMask[]``, sections 7.1.1 and 7.1.4 (with
# GL_ARB_shader_viewport_layer_array for the vertex stage) ``out int gl_Layer`` and ``out int gl_ViewportIndex``, and
# GL_ARB_shader_stencil_export ``out int gl_FragStencilRefARB``, which HLSL's ``SV_StencilRef`` declares ``uint``.
_SIGNED_BUILTIN_OUTPUTS = frozenset(
    {
        "gl_SampleMask[0]",
        "gl_Layer",
        "gl_ViewportIndex",
        "gl_FragStencilRefARB",
        "gl_PrimitiveShadingRateEXT",
    }
)


def builtin_output_value(codegen, output_name, rendered, value_type):
    """``rendered``, a value of ``value_type``, converted for storing into the stage output ``output_name``.

    A uint sample mask, layer, viewport index or stencil reference is stored as an int; GLSL's uint-to-int conversion keeps its bits
    (section 5.4.1).
    """
    note_builtin_store(codegen, output_name)
    if output_name not in _SIGNED_BUILTIN_OUTPUTS:
        return rendered
    unsigned = str(rendered).lstrip().startswith("uint(")
    if value_type and codegen.map_type(value_type) == "int" and not unsigned:
        # An int value written for a ``uint`` member is rendered as its ``uint`` conversion.
        return rendered
    if _is_int_conversion(rendered):
        return rendered
    return f"int({rendered})"


def _is_int_conversion(rendered):
    """Whether ``rendered`` is one ``int(...)`` call, as a store converted for its expected type already is."""
    text = str(rendered).strip()
    if not text.startswith("int(") or not text.endswith(")"):
        return False
    depth = 0
    for index, character in enumerate(text[3:], start=3):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index == len(text) - 1
    return False


def flattened_stage_output_assignment(codegen, expression):
    """The flattened local a plain ``=`` assignment replaces as a whole, or ``None``."""
    if not isinstance(expression, AssignmentNode):
        return None
    if getattr(expression, "operator", "=") != "=":
        return None
    target = getattr(expression, "target", None)
    if not isinstance(target, IdentifierNode):
        return None
    name = target.name
    return name if name in codegen.flattened_stage_variables else None


def render_flattened_stage_output_store(codegen, variable_name, value, indent):
    """GLSL statements storing ``value`` into the outputs of the flattened local ``variable_name``."""
    type_name = codegen.current_stage_return_type
    struct = codegen.structs_by_name.get(type_name)
    member_map = codegen.current_stage_outputs.get(variable_name) or {}
    members = list(getattr(struct, "members", None) or []) if struct else []
    field_values = (
        codegen.stage_struct_constructor_field_values(value, members)
        if members and member_map
        else None
    )
    if field_values is None:
        _refuse(
            codegen,
            variable_name,
            type_name,
            value,
            "flattened-stage-output-value",
            f"only a constructor of '{type_name}' can be stored member by member",
        )
    for _member, argument in field_values:
        if _reads_flattened_local(codegen, argument):
            _refuse(
                codegen,
                variable_name,
                type_name,
                value,
                "flattened-stage-output-self-reference",
                "a constructor argument reads a stage output the store replaces",
            )
    indent_str = "    " * indent
    code = ""
    for member, argument in field_values:
        output_name = member_map.get(member.name)
        if output_name is None:
            _refuse(
                codegen,
                variable_name,
                type_name,
                value,
                "flattened-stage-output-member",
                f"member '{member.name}' has no GLSL stage output",
            )
        member_type = codegen.member_type_name(member)
        rendered = codegen.generate_expression_with_expected(argument, member_type)
        rendered = builtin_output_value(codegen, output_name, rendered, member_type)
        code += f"{indent_str}{output_name} = {rendered};\n"
    return code


def render_stage_struct_value_return(codegen, value, indent):
    """GLSL statements returning ``value``, any expression of the entry's output structure, or ``None``.

    An entry such as ``return make(p);`` returns its outputs through a call, which GLSL cannot return from
    ``void main()``. The value is kept in a local of the structure and each member copied to its output.
    """
    type_name = codegen.current_stage_return_type
    member_map = codegen.current_stage_output_member_map
    struct = codegen.structs_by_name.get(type_name)
    if not member_map or struct is None:
        return None
    members = list(getattr(struct, "members", None) or [])
    if any(member.name not in member_map for member in members):
        return None
    indent_str = "    " * indent
    local = codegen.glsl_generated_module_identifier(
        ("stage-io", "stage-return-value", type_name), "crossgl_stage_return"
    )
    rendered = codegen.generate_expression_with_expected(value, type_name)
    code = f"{indent_str}{codegen.map_type(type_name)} {local} = {rendered};\n"
    for member in members:
        member_name = codegen.glsl_struct_member_name(type_name, member.name)
        output_name = member_map[member.name]
        stored = builtin_output_value(
            codegen,
            output_name,
            f"{local}.{member_name}",
            codegen.member_type_name(member),
        )
        code += f"{indent_str}{output_name} = {stored};\n"
    return code


def stage_outputs_used_whole(codegen, function, type_name, names):
    """The locals in ``names``, of the output structure ``type_name``, that ``function`` needs as real variables.

    A local whose members alone are read and written needs no variable, because its members are the outputs. One
    passed to a function, copied, or given a value other than a constructor stays a structure, and returning it
    copies its members to the outputs (:func:`render_stage_struct_value_return`). So do two locals of the type:
    only one of them is returned, and both would write the same outputs.
    """
    names = set(names)
    if len(names) > 1:
        return names
    struct = codegen.structs_by_name.get(type_name)
    members = list(getattr(struct, "members", None) or [])
    member_uses = set()
    stores = []
    for node in codegen.walk_ast(function.body):
        if isinstance(node, MemberAccessNode):
            member_uses.add(id(node.object))
        elif isinstance(node, ReturnNode):
            member_uses.add(id(node.value))
        elif isinstance(node, AssignmentNode) and node.operator == "=":
            if getattr(node.target, "name", None) in names:
                member_uses.add(id(node.target))
                stores.append((node.target.name, node.value))
        elif isinstance(node, VariableNode) and node.name in names:
            if node.initial_value is not None:
                stores.append((node.name, node.initial_value))
    whole = {
        node.name
        for node in codegen.walk_ast(function.body)
        if isinstance(node, IdentifierNode)
        and node.name in names
        and id(node) not in member_uses
    }
    previous = codegen.current_stage_return_type
    codegen.current_stage_return_type = type_name
    try:
        for name, value in stores:
            reads = {
                node.name
                for node in codegen.walk_ast(value)
                if isinstance(node, IdentifierNode)
            }
            if (
                codegen.stage_struct_constructor_field_values(value, members) is None
                or reads & names
            ):
                whole.add(name)
    finally:
        codegen.current_stage_return_type = previous
    return whole


def refuse_unwritten_entry_return(codegen, value):
    """Refuse a value a stage entry returns when no GLSL output receives it.

    A GLSL entry is ``void main()``, so a value the CrossGL entry returns reaches the pipeline only through the
    stage outputs its return type maps to. When none does (a closest-hit or compute entry's value, or an output
    structure with a member that has no GLSL output), the value would be evaluated as a statement and
    discarded, and the shader would compute something other than the source.
    """
    return_type = codegen.current_stage_return_type
    if not return_type or return_type == "void":
        return
    stage = codegen.current_stage_entry_type or "stage"
    location = getattr(value, "source_location", None)
    where = f" at {location}" if location is not None else ""
    raise OpenGLRefusal(
        f"OpenGL {stage} entry point returns '{return_type}'{where}, and GLSL has no "
        f"stage output that receives the value"
    )


def _names_local(codegen, expression, name):
    return any(
        isinstance(node, IdentifierNode) and node.name == name
        for node in codegen.walk_ast(expression)
    )


def _reads_flattened_local(codegen, expression):
    names = codegen.flattened_stage_variables
    for node in codegen.walk_ast(expression):
        if isinstance(node, IdentifierNode) and node.name in names:
            return True
    return False


def _refuse(codegen, variable_name, type_name, value, reason, detail):
    from .GLSL_codegen import OpenGLStructConstructionError

    raise OpenGLStructConstructionError(
        f"OpenGL cannot store a value into stage output '{variable_name}' of type "
        f"'{type_name}': GLSL declares its members as separate outputs, and {detail}",
        destination_type=type_name,
        reason=reason,
        source_location=getattr(value, "source_location", None),
    )
