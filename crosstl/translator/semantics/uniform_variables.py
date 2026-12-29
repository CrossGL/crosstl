"""Module-scope uniform address-space variables in CrossGL, declared as the constant blocks every generator binds.

CrossGL also writes a constant buffer the WGSL way, as a module-scope variable in the ``uniform`` address space with
a group and a binding, ``@group(0) @binding(2) var<uniform> x: T`` (WGSL, "Address Spaces"). The CUDA and HIP
importers write ``__constant__`` memory in this form. The variable is the buffer's whole content, read-only in every
invocation and set by the host. The generators other than SPIR-V's printed the declaration as a plain global: HLSL
placed it in the ``$Globals`` constant buffer and GLSL in the default uniform block, so the group and binding the host
binds were lost, and GLSL for Vulkan, which has no default uniform block, rejected it.

For every target without its own spelling, :func:`lower_uniform_variables` declares each such variable as a constant
block of the same group and binding, ``cbuffer x_block @group(g) @binding(b) { T x; }``, keeping the variable's other
attributes (such as ``@buffer_layout``). The block holds one ``T`` at byte 0 and its member keeps the variable's name,
so every reference reads the block member unchanged. A block is laid out by the rules of a constant block: those of
the target, or the ``@buffer_layout`` it carries (:mod:`.constant_buffer_layouts`).

A variable with an initializer holds that value and nothing writes it in any invocation, so it becomes the program
constant ``const T x = init;``. That is the meaning of an OpenCL program-scope ``__constant`` variable, which must be
initialized and which the host cannot write (OpenCL C 3.0, "__constant (or constant)"). It is also what a CUDA
``__constant__`` variable with an initializer holds until the host writes it with ``cudaMemcpyToSymbol``; a host
that does must bind a constant buffer instead. The generators had dropped the initializer: HLSL kept it only as the
reflected default of a ``$Globals`` member, which no runtime applies, and MSL declared a buffer argument the host
had to fill.

The same variable without the address space, ``uniform T x @set(g) @binding(b);``, is what the WGSL and SPIR-V importers
write. HLSL output lost its binding the same way and packed a structure by HLSL's rules, so for the HLSL targets it
becomes such a block too. Its layout is std140 unless it carries another, as in GLSL output. GLSL output declares a
structure as a block itself, but a default-block ``uniform vec4 x`` has no binding (GLSL 4.60 section 4.4.6), so the
other types become such a block for the GLSL targets.

Metal output computes with 8- and 16-bit numbers in 32 bits and widened the arrays of a block with their elements, so
``__constant__ unsigned char table[64]`` was read as 64 words. A structure's members keep their own types there, so
such an array becomes the only member of one.

CUDA and HIP declare the variable natively, as ``__constant__`` memory, and CrossGL and WGSL output keep it as
written.
"""

from __future__ import annotations

from .. import ast as A
from .compute_entry_values import _global_names, _unique
from .constant_memory import record_block_name
from .device_private_globals import _make_names_unique
from .hub_types import iter_functions, type_from_node
from .rewrite import child_slot_list, get_child, set_child
from .storage_blocks import _literal_int
from .structured_layouts import HLSL_TARGETS
from .written_globals import is_plain_value

__all__ = ["KEEPING_TARGETS", "literal_counts", "lower_uniform_variables"]

# WebGL has no ``binding`` qualifier, so its output keeps the plain uniform the host sets by name.
_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl"})
KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "wgsl"})


def _is_uniform_variable(node) -> bool:
    if not isinstance(node, A.VariableNode) or not getattr(
        node, "is_var_address_space", False
    ):
        return False
    qualifiers = [
        str(q).lower()
        for q in (
            getattr(node, "address_space_qualifiers", None)
            or getattr(node, "qualifiers", None)
            or []
        )
    ]
    return qualifiers == ["uniform"]


def _is_bound_uniform(node, structs) -> bool:
    """Whether ``node`` is ``uniform T x`` with a binding, for a ``T`` of numbers."""
    return (
        isinstance(node, A.VariableNode)
        and [str(q).lower() for q in getattr(node, "qualifiers", None) or []]
        == ["uniform"]
        and getattr(node, "initial_value", None) is None
        and "binding" in _attribute_names(node)
        and is_plain_value(node.var_type, structs)
    )


def _attribute_names(node):
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


def literal_counts(type_node):
    """``array<T, N>`` keeps its count as written; a block member's count is an expression."""
    while isinstance(type_node, A.ArrayType):
        size = type_node.size
        if isinstance(size, (int, str)) and not isinstance(size, bool):
            count = _literal_int(size)
            if count is not None:
                type_node.size = A.LiteralNode(count, A.PrimitiveType("int"))
        type_node = type_node.element_type
    return type_node


def _is_storage_table(variable, structs) -> bool:
    """Whether a WGSL storage buffer of ``variable``'s own type has the offsets of its C declaration.

    That holds for arrays of 32-bit numbers and vectors of two or four of them, and of structures of these. The WGSL
    generator declares such a table as read-only storage where a uniform buffer would space its elements apart.
    """
    element = variable.var_type
    if not isinstance(element, A.ArrayType) or "packed" in _attribute_names(variable):
        return False
    while isinstance(element, A.ArrayType):
        element = element.element_type
    struct = structs.get(getattr(element, "name", None))
    if isinstance(struct, A.EnumNode):
        members = [struct.underlying_type or A.PrimitiveType("int")]
    elif struct is None:
        members = [element]
    else:
        members = [member.member_type for member in struct.members or []]
    return bool(members) and all(
        (value := type_from_node(member)) is not None
        and value.kind != "b"
        and value.bits == 32
        and value.lanes != 3
        for member in members
    )


def _is_narrow_table(variable, structs) -> bool:
    """Whether ``variable`` is an array of integers of 8 or 16 bits that has the source's own layout."""
    element = variable.var_type
    if not isinstance(element, A.ArrayType) or (
        "buffer_layout" not in _attribute_names(variable)
    ):
        return False
    while isinstance(element, A.ArrayType):
        element = element.element_type
    enum = structs.get(getattr(element, "name", None))
    if isinstance(enum, A.EnumNode) and enum.underlying_type is not None:
        element = enum.underlying_type
    value = type_from_node(element)
    return value is not None and value.kind in "iu" and value.bits < 32


def _points_to_rows(node, name, rows) -> bool:
    """Whether an expression below ``node`` takes fewer than ``rows`` subscripts of the array ``name``.

    Its value is a pointer to rows then, which Metal output writes as a structure only for buffers.
    """
    taken = 0
    while isinstance(node, A.ArrayAccessNode):
        if _points_to_rows(node.index_expr, name, rows):
            return True
        node, taken = node.array_expr, taken + 1
    if isinstance(node, A.IdentifierNode):
        return node.name == name and taken < rows
    return any(
        _points_to_rows(get_child(node, field, key), name, rows)
        for field, key in child_slot_list(node)
    )


def _has_row_pointers(program, table) -> bool:
    """Whether ``program`` makes a pointer to rows of the array of arrays ``table``."""
    rows, element = 0, table.var_type.element_type
    while isinstance(element, A.ArrayType):
        rows, element = rows + 1, element.element_type
    return any(
        _points_to_rows(function.body, table.name, rows)
        for function in iter_functions(program)
        if rows and isinstance(getattr(function, "body", None), A.ASTNode)
    )


def _read_member(node, name, member):
    """Write each use of the variable ``name`` below ``node`` as its ``member``."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and child.name == name:
            set_child(node, field, key, A.MemberAccessNode(child, member))
        else:
            _read_member(child, name, member)


def _wrap_tables(program, tables, used):
    """Declare each array of ``tables`` as the only member of a structure of its own."""
    functions = list(iter_functions(program))
    _make_names_unique(program, functions, tables)
    for table in tables:
        literal_counts(table.var_type)
        # ``@packed`` says how the elements are stored.
        attributes = table.attributes or []
        packed = [a for a in attributes if str(a.name).lower() == "packed"]
        table.attributes = [a for a in attributes if a not in packed]
        struct = A.StructNode(
            _unique(f"{table.name}_table", used),
            [A.StructMemberNode("elements", table.var_type, attributes=packed)],
        )
        program.structs = [*(program.structs or []), struct]
        table.var_type = A.NamedType(struct.name)
        for function in functions:
            if isinstance(getattr(function, "body", None), A.ASTNode):
                _read_member(function.body, table.name, "elements")


def lower_uniform_variables(program, target) -> None:
    """Declare ``program``'s module-scope ``var<uniform>`` variables as constant blocks for ``target``."""
    target = str(target or "")
    # WGSL's ``var<uniform>`` has the layout of a uniform buffer only; another one is written as a block of words.
    laid_out_only = target == "wgsl"
    if not isinstance(program, A.ShaderNode) or (
        target in KEEPING_TARGETS and not laid_out_only
    ):
        return
    structs = {struct.name: struct for struct in program.structs or []}
    in_glsl = str(target).lower() in _GLSL_TARGETS
    bound = in_glsl or str(target).lower() in HLSL_TARGETS
    variables = [
        v
        for v in getattr(program, "global_variables", None) or []
        if _is_uniform_variable(v)
        and (
            not laid_out_only
            or "buffer_layout" in _attribute_names(v)
            and not _is_storage_table(v, structs)
        )
        or bound
        and _is_bound_uniform(v, structs)
        and not (in_glsl and getattr(v.var_type, "name", None) in structs)
    ]
    if not variables:
        return
    if getattr(program, "cbuffers", None) is None:
        program.cbuffers = []
    if getattr(program, "constants", None) is None:
        program.constants = []
    used = _global_names(program)
    if target == "metal":
        tables = [
            v
            for v in variables
            if getattr(v, "initial_value", None) is None
            and _is_narrow_table(v, structs)
            and not _has_row_pointers(program, v)
        ]
        _wrap_tables(program, tables, used)
    for variable in variables:
        literal_counts(variable.var_type)
        program.global_variables.remove(variable)
        if getattr(variable, "initial_value", None) is not None:
            constant = A.ConstantNode(
                variable.name, variable.var_type, variable.initial_value
            )
            constant.source_location = getattr(variable, "source_location", None)
            program.constants.append(constant)
            continue
        attributes = list(variable.attributes or [])
        if not getattr(variable, "is_var_address_space", False) and (
            "buffer_layout" not in _attribute_names(variable)
        ):
            attributes.append(
                A.AttributeNode("buffer_layout", [A.IdentifierNode("std140")])
            )
        # ``@packed`` says how the block stores its member.
        packed = [a for a in attributes if str(a.name).lower() == "packed"]
        block = A.StructNode(
            _unique(f"{variable.name}_block", used),
            [A.StructMemberNode(variable.name, variable.var_type, attributes=packed)],
            attributes=[a for a in attributes if a not in packed],
        )
        block.is_cbuffer = True
        record_block_name(variable, block)
        block.annotations.update(variable.annotations)
        block.source_location = getattr(variable, "source_location", None)
        program.cbuffers.append(block)
