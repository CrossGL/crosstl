"""Shared pieces of the passes that rewrite an HLSL-style stage interface into GLSL's stage variables.

HLSL passes a geometry or tessellation stage its vertices as entry-point arrays of structures (``triangle V v[3]``,
``InputPatch<V, N>``, ``OutputPatch<V, N>``) and links stages by semantic. GLSL and SPIR-V declare one arrayed stage
variable per structure member and link stages by location. :mod:`.geometry_streams` and
:mod:`.tessellation_patches` both need to

* read the semantic, built-in and explicit location a structure member carries;
* declare a user varying where the neighbouring stage declares the same member (:func:`neighbour_varying`): at its
  explicit ``location``, else at the fixed location of its semantic, else under its own name in GLSL output, which
  OpenGL links by, and at the location the structure allocates it in SPIR-V output (:func:`allocated_locations`,
  :mod:`..codegen.stage_io_semantic_locations`);
* name a located varying as no other declaration is (:class:`FreshNames`);
* rewrite ``v[i].member`` reads of an entry-point array into reads of those variables, or build a local copy of the
  array when it is used otherwise (:func:`rewrite_array_reads`).
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.interface_qualifiers import INTERFACE_QUALIFIER_ATTRIBUTES
from ..codegen.stage_io_semantic_locations import (
    LINKED_LOCATION,
    allocate_locations,
    semantic_location,
)
from .rewrite import child_slots, get_child, set_child

__all__ = [
    "GLSL_TARGETS",
    "INTERPOLATION",
    "SPIRV_TARGETS",
    "FreshNames",
    "builtin",
    "call_statement",
    "explicit_location",
    "function_local_names",
    "indexed",
    "int_literal",
    "is_linked_by_name",
    "is_system_value",
    "is_written",
    "literal_int",
    "allocated_locations",
    "location_span",
    "member_type",
    "neighbour_varying",
    "per_vertex_builtin",
    "replace_statement",
    "rewrite_array_reads",
    "semantic",
    "slots",
    "stage_name",
    "stages",
    "taken_locations",
    "type_name",
    "varying_declaration",
]

GLSL_TARGETS = frozenset({"opengl", "glsl"})
SPIRV_TARGETS = frozenset({"vulkan", "spirv"})
INTERPOLATION = frozenset({"flat", "noperspective", "centroid", "sample", "smooth"})
_NO_SEMANTIC = INTERFACE_QUALIFIER_ATTRIBUTES | {
    "column_major",
    "component",
    "location",
    "row_major",
    "stream",
    LINKED_LOCATION,
}


def stages(program):
    found = getattr(program, "stages", None) or {}
    return list(found.values()) if isinstance(found, dict) else list(found)


def stage_name(stage):
    value = getattr(stage, "stage", None)
    return str(getattr(value, "value", value) or "").lower()


def type_name(type_node):
    if isinstance(type_node, str):
        return type_node
    return getattr(type_node, "name", None)


def member_type(member):
    return getattr(member, "member_type", None) or getattr(member, "param_type", None)


def int_literal(value):
    return A.LiteralNode(int(value), A.PrimitiveType("int"))


def literal_int(node):
    if isinstance(node, int) and not isinstance(node, bool):
        return node
    value = getattr(node, "value", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def attribute_text(argument):
    """The text of a string or bare-identifier attribute argument: ``"tri"`` and ``tri`` both give ``tri``."""
    if isinstance(argument, A.IdentifierNode):
        text = argument.name
    else:
        text = getattr(argument, "value", argument)
    return str(text).strip().strip("\"'")


def semantic(node):
    """The semantic attribute of a member or parameter: its first attribute that is no qualifier or layout."""
    for attr in getattr(node, "attributes", None) or []:
        name = str(getattr(attr, "name", ""))
        if name.lower() in _NO_SEMANTIC:
            continue
        return name
    return None


def builtin(node):
    found = semantic(node)
    return found if found is not None and found.startswith("gl_") else None


def is_system_value(node):
    found = semantic(node)
    return found is not None and found.upper().startswith("SV_")


def explicit_location(node):
    for attr in getattr(node, "attributes", None) or []:
        if str(getattr(attr, "name", "")).lower() == "location":
            return literal_int((attr.arguments or [None])[0])
    return None


def location_span(type_node, structs=None):
    """Locations a varying of ``type_node`` occupies, counted as the SPIR-V emitter counts them.

    One of the ``structs``, a structure by its name, takes those of its members.
    """
    if isinstance(type_node, A.ArrayType):
        return max(literal_int(type_node.size) or 1, 1) * location_span(
            type_node.element_type, structs
        )
    if isinstance(type_node, A.MatrixType):
        return int(type_node.cols)
    struct = structs.get(type_name(type_node)) if structs else None
    if struct is not None:
        return sum(
            location_span(member_type(member), structs) for member in struct.members
        )
    return 1


def allocated_locations(members):
    """``member name -> location`` of each user varying of ``members`` as the SPIR-V emitter allocates it.

    Built-ins and system values take no location; the others keep their explicit or semantic location, or take the
    next free one (:func:`..codegen.stage_io_semantic_locations.allocate_locations`).
    """
    names, entries = [], []
    for member in members:
        if builtin(member) is not None or is_system_value(member):
            continue
        fixed = explicit_location(member)
        if fixed is None:
            fixed = semantic_location(semantic(member))
        names.append(member.name)
        entries.append((fixed, location_span(member_type(member))))
    return dict(zip(names, allocate_locations(entries)))


def is_linked_by_name(member):
    """Whether GLSL output declares the user varying ``member`` without a location, so that it links by its name."""
    return (
        builtin(member) is None
        and not is_system_value(member)
        and explicit_location(member) is None
        and semantic_location(semantic(member)) is None
    )


def taken_locations(members):
    """The locations that the explicit or semantic locations of ``members`` cover."""
    taken = set()
    for member in members:
        if builtin(member) is not None or is_system_value(member):
            continue
        fixed = explicit_location(member)
        if fixed is None:
            fixed = semantic_location(semantic(member))
        if fixed is not None:
            taken.update(range(fixed, fixed + location_span(member_type(member))))
    return taken


def neighbour_varying(
    lowering, struct_name, member, allocated, prefix, var_type, qualifiers
):
    """The stage variable for a user varying the neighbouring stage declares from the same structure member.

    ``allocated`` is the structure's :func:`allocated_locations`. GLSL output declares a member whose semantic has no
    fixed location without one, so OpenGL links it by its name (:mod:`..codegen.glsl_spirv_varying_locations`); the
    variable then has the member's name too, and keeps its location for a SPIR-V compilation of the source. Any
    other variable is named ``prefix`` and the member's name.

    ``lowering`` is the pass at work: its ``target``, the ``stage`` it lowers, its ``fresh`` names and its
    ``refuse(detail, reason)``, which raises when that name is not free.
    """
    if lowering.target in GLSL_TARGETS and is_linked_by_name(member):
        if not lowering.fresh.take_linked(lowering.stage, member.name):
            lowering.refuse(
                f"member '{struct_name}.{member.name}' (semantic {semantic(member) or 'none'}) has no GLSL location, "
                "so it links by name, and another declaration of the lowered stage has that name",
                "unlocated-varying",
            )
        variable = varying_declaration(
            member.name, member, var_type, allocated[member.name], qualifiers
        )
        variable.attributes[0].name = LINKED_LOCATION
        return variable
    return varying_declaration(
        lowering.fresh(f"{prefix}_{member.name}"),
        member,
        var_type,
        allocated[member.name],
        qualifiers,
    )


def varying_declaration(name, member, var_type, location, qualifiers):
    """A located stage variable for ``member``, keeping its semantic and interpolation attributes."""
    attributes = [A.AttributeNode("location", [int_literal(location)])]
    found = semantic(member)
    if found is not None:
        # Kept so that cross-stage validation matches the varying with the neighbouring stage's member.
        attributes.append(A.AttributeNode(found))
    attributes += [
        A.AttributeNode(attr.name)
        for attr in member.attributes or []
        if str(attr.name).lower() in INTERPOLATION
    ]
    return A.VariableNode(
        name=name, var_type=var_type, attributes=attributes, qualifiers=list(qualifiers)
    )


class FreshNames:
    """Allocates names no declaration of a program uses yet."""

    def __init__(self, program):
        self.program = program
        self.names = _declared_names(program)
        self.linked = set()

    def __call__(self, preferred):
        name, index = preferred, 0
        while name in self.names:
            index += 1
            name = f"{preferred}{index}"
        self.names.add(name)
        return name

    def take_linked(self, stage, name):
        """Whether ``name`` is free at module scope in ``stage``, which it then no longer is."""
        if (id(stage), name) in self.linked or name in _module_names(
            self.program, stage
        ):
            return False
        self.linked.add((id(stage), name))
        return True


def rewrite_array_reads(function, name, element_type, count, sources, refuse):
    """Rewrite ``name[i].member`` reads in ``function`` into ``sources[member](i)``.

    ``sources`` maps each member name (``None`` for an array of plain values) to a function from an index
    expression to the expression that reads it. When ``name`` is used other than through such reads (as a whole,
    written, or indexed without a member), the reads are left alone and the statements that build a local copy
    ``element_type name[count]`` are returned for the caller to prepend; otherwise the result is empty.
    """
    has_members = None not in sources
    if name in function_local_names(function):
        refuse(
            f"'{function.name}' declares a local '{name}' that shadows its vertex array",
            "shadowed-array",
        )
    uses, reads = 0, []
    for parent, field, key, node in slots(function.body):
        if isinstance(node, A.IdentifierNode) and node.name == name:
            uses += 1
        access = _array_read(node, name, has_members)
        if access is not None and not is_written(parent, field, node):
            reads.append((parent, field, key, access))
    if uses != len(reads):
        statements = [
            A.VariableNode(
                name=name, var_type=A.ArrayType(element_type, int_literal(count))
            )
        ]
        for index in range(count):
            for member, source in sources.items():
                target = A.ArrayAccessNode(A.IdentifierNode(name), int_literal(index))
                if member is not None:
                    target = A.MemberAccessNode(target, member)
                statements.append(A.AssignmentNode(target, source(int_literal(index))))
        return statements
    for parent, field, key, (index, member) in reads:
        if member not in sources:
            refuse(f"vertex array '{name}' has no member '{member}'", "array-member")
        set_child(parent, field, key, sources[member](index))
    return []


def per_vertex_builtin(array, name):
    """``index -> array[index].name``, a read or write of a ``gl_in[]`` or ``gl_out[]`` built-in."""

    def source(index):
        return A.MemberAccessNode(
            A.ArrayAccessNode(A.IdentifierNode(array), index), name
        )

    return source


def indexed(name):
    """``index -> name[index]``, a read or write of an arrayed stage variable."""

    def source(index):
        return A.ArrayAccessNode(A.IdentifierNode(name), index)

    return source


def call_statement(name, arguments=()):
    return A.ExpressionStatementNode(
        A.FunctionCallNode(A.IdentifierNode(name), list(arguments))
    )


def slots(root):
    """``(parent, field, key, child)`` for every child under ``root``, parents before children, each once."""
    stack, seen = [root], set()
    while stack:
        parent = stack.pop()
        if id(parent) in seen or not isinstance(parent, A.ASTNode):
            continue
        seen.add(id(parent))
        children = []
        for field, key in child_slots(parent):
            child = get_child(parent, field, key)
            yield parent, field, key, child
            children.append(child)
        stack.extend(reversed(children))


def is_written(parent, field, node):
    if isinstance(parent, A.AssignmentNode) and parent.target is node:
        return True
    return isinstance(parent, A.UnaryOpNode) and parent.operator in ("++", "--")


def replace_statement(body, statement, replacement):
    """Replace ``statement`` under ``body`` by the statement list ``replacement``."""
    for parent, field, key, node in slots(body):
        if node is not statement:
            continue
        container = getattr(parent, field)
        if (
            key is not None
            and isinstance(container, list)
            and isinstance(parent, A.BlockNode)
        ):
            container[key : key + 1] = replacement
        else:
            set_child(parent, field, key, A.BlockNode(replacement))
        return
    raise AssertionError("statement not found in its function body")


def function_local_names(function):
    names = set()
    for _, _, _, node in slots(function.body):
        if isinstance(node, A.VariableNode):
            names.add(node.name)
    return names


def _array_read(node, name, has_members):
    """``(index, member)`` when ``node`` reads ``name[index].member`` (or ``name[index]`` for plain values)."""
    if has_members:
        if not isinstance(node, A.MemberAccessNode):
            return None
        array = node.object_expr
        member = node.member
    else:
        array, member = node, None
    if (
        isinstance(array, A.ArrayAccessNode)
        and isinstance(array.array_expr, A.IdentifierNode)
        and array.array_expr.name == name
    ):
        return array.index_expr, member
    return None


def _module_names(program, stage):
    """The names ``stage`` sees at module scope, among them the members of constant buffers, as GLSL declares them."""
    fields = ("structs", "global_variables", "constants", "functions", "cbuffers")
    declared = [
        node for field in fields for node in getattr(program, field, None) or []
    ]
    for buffer in getattr(program, "cbuffers", None) or []:
        declared += getattr(buffer, "members", None) or []
    declared += getattr(stage, "local_variables", None) or []
    declared += getattr(stage, "local_functions", None) or []
    return {node.name for node in declared if isinstance(node, A.ASTNode)}


def _declared_names(program):
    names = set()
    stack, seen = [program], set()
    while stack:
        node = stack.pop()
        if id(node) in seen or not isinstance(node, A.ASTNode):
            continue
        seen.add(id(node))
        name = getattr(node, "name", None)
        if isinstance(name, str):
            names.add(name)
        stack.extend(get_child(node, f, k) for f, k in child_slots(node))
    return names
