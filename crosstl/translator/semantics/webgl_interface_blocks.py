"""Interface blocks between the stages for WebGL 2, whose GLSL ES 3.00 has them for uniforms only (ESSL 3.00 section 4.3.7).

A vertex output and a fragment input have no location there either: a vertex output reaches the fragment input of the
same name. :func:`split_webgl_interface_blocks` declares one variable for each member of a block:

.. code-block:: glsl

    layout(location = 2) out Data { vec2 uv; flat uint id; } o;     // o.uv = p;

    out vec2 cgl_location_2;                                        // cgl_location_2 = p;
    flat out uint cgl_location_3;

A block with a location gives its members consecutive ones, and a member's own starts the count again (GLSL 4.60 section
4.4.1). The generator names those variables after their locations. A block without one is linked by its name, so its
members become ``Data_uv`` and ``Data_id``, whether or not the block has an instance name. A structure variable with a
location is split like a block.

GLSL ES 3.20 has the blocks, but no version has a stage input or output of a structure that contains an array (sections
4.3.4 and 4.3.6). :func:`split_es_structure_varyings` splits those for the other GLSL ES versions and leaves the blocks.

In an array of blocks or structures each member becomes an array: ``o[i].uv`` is ``Data_uv[i]``. The members of all
elements take the locations that the elements take, one member after the other, in both stages.

What cannot be written so is refused, as an expression that takes a whole structure is.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .compute_entry_values import _unique
from .hub_types import iter_functions
from .rewrite import child_slots, clone, get_child, set_child
from .stage_varyings import (
    builtin,
    explicit_location,
    int_literal,
    location_span,
    stages,
)

__all__ = [
    "ESStructureVaryingError",
    "WebGLInterfaceBlockError",
    "split_es_structure_varyings",
    "split_webgl_interface_blocks",
]

_BLOCK = "glsl_interface_block"
_INTERPOLATION = frozenset({"flat", "smooth", "noperspective", "centroid", "sample"})


class WebGLInterfaceBlockError(TranslationDiagnostic):
    """An interface block whose members cannot be declared one by one."""

    code = f"{CODE_PREFIX}webgl-interface-block-unsupported"
    missing_capabilities = ("stage.interface-blocks",)


class ESStructureVaryingError(TranslationDiagnostic):
    """A stage input or output of a structure whose members cannot be declared one by one."""

    code = f"{CODE_PREFIX}gles-structure-varying-unsupported"
    missing_capabilities = ("stage.structure-varyings",)


def split_webgl_interface_blocks(program, target) -> None:
    """Replace the input and output blocks of ``program`` by one stage variable for each member, for WebGL."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    holders, structs = _declared_structs(program)
    blocks = {
        name: struct
        for name, struct in structs.items()
        if _attribute(struct, _BLOCK) is not None
        and not _block_name(struct).startswith("gl_")
    }
    split = _Split(program, structs, blocks)
    for holder in holders:
        for struct in holder:
            # The list holds the program's enumerations as well.
            if isinstance(struct, A.StructNode):
                split.members_of(struct)
    if split.places:
        split.rewrite()
    for holder in holders:
        holder[:] = [struct for struct in holder if struct.name not in blocks]


def split_es_structure_varyings(program) -> None:
    """Replace each located input or output of ``program`` that is a structure with an array in it by its members."""
    holders, structs = _declared_structs(program)
    split = _StructureSplit(program, structs, {})
    for holder in holders:
        for struct in holder:
            if isinstance(struct, A.StructNode):
                split.members_of(struct)
    if split.places:
        split.rewrite()


def _declared_structs(program):
    """The lists of ``program`` that hold structures, and the structures by name."""
    holders = [program.structs]
    holders += [
        getattr(stage, "local_structs", None) or [] for stage in stages(program)
    ]
    structs = {
        struct.name: struct
        for holder in holders
        for struct in holder
        if isinstance(struct, A.StructNode)
    }
    return holders, structs


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(attribute.name).lower() == name:
            return attribute
    return None


def _block_name(struct):
    """The name of a block in the source, which the structure has unless another declaration took it."""
    named = _attribute(struct, "glsl_interface_block_name")
    if named is None or not named.arguments:
        return struct.name
    argument = named.arguments[0]
    return str(getattr(argument, "name", None) or getattr(argument, "value", argument))


class _Split:
    def __init__(self, program, structs, blocks):
        self.program = program
        self.structs = structs
        self.blocks = blocks
        self.places = (
            {}
        )  # Structure of a stage interface -> {path in the source: member name}
        self.declared = {
            str(node.name)
            for function in iter_functions(program)
            for node in [*(function.parameters or []), *_walk(function.body)]
            if isinstance(node, (A.ParameterNode, A.VariableNode))
        }
        # Members of a block without an instance name, which the importer puts in the stage's structure themselves.
        self.loose = {
            member.name: f"{_block_name(struct)}_{member.name}"
            for struct in blocks.values()
            if _attribute(struct, "glsl_interface_instance") is None
            and _attribute(struct, "location") is None
            for member in struct.members
            if explicit_location(member) is None
        }

    def refuse(self, place, reason):
        raise WebGLInterfaceBlockError(
            f"'{'.'.join(place)}' {reason}; GLSL ES 3.00 has no interface blocks between the stages, and its members "
            "cannot be declared one by one",
            target="webgl",
        )

    def members_of(self, struct):
        """Give ``struct`` the members of the blocks it holds, where it is a stage's input or output structure."""
        if struct.name in self.blocks:
            return
        held = [m for m in struct.members if self.is_split(m)]
        loose = [
            m
            for m in struct.members
            if m.name in self.loose
            and explicit_location(m) is None
            and builtin(m) is None
        ]
        if not held and not (loose and struct.name in self.interface_structures()):
            return
        places, members = {}, []
        for member in struct.members:
            if member in held:
                members += self.leaves(member, places)
                continue
            if member in loose:
                places[(member.name,)] = member.name = self.loose[member.name]
            members.append(member)
        names = [member.name for member in members]
        for name in names:
            located = explicit_location(members[names.index(name)]) is not None
            if names.count(name) > 1 or (
                name in self.declared and not located and name in places.values()
            ):
                self.refuse((name,), "would be the name of two variables")
        struct.members = members
        self.places[struct.name] = places

    def interface_structures(self):
        """The structures the entry points take and return."""
        found = set()
        for stage in stages(self.program):
            entry = getattr(stage, "entry_point", None)
            if entry is not None:
                kinds = [
                    entry.return_type,
                    *(p.param_type for p in entry.parameters or []),
                ]
                found |= {getattr(kind, "name", None) for kind in kinds}
        return found

    def is_split(self, member):
        # A structure can declare an enumeration among its members.
        kind = getattr(member, "member_type", None)
        while isinstance(kind, A.ArrayType):
            kind = kind.element_type
        name = getattr(kind, "name", None)
        return name in self.blocks or (
            name in self.structs and explicit_location(member) is not None
        )

    def leaves(self, member, places):
        """The members that replace ``member`` of a stage's structure, noted in ``places`` under their old paths."""
        location = explicit_location(member)
        block = self.structs.get(getattr(_element(member.member_type), "name", None))
        prefix = _block_name(block) if block is not None else member.name
        modifiers = [
            attribute
            for attribute in member.attributes or []
            if str(attribute.name).lower() in _INTERPOLATION
        ]
        qualifiers = [
            q
            for q in getattr(member, "qualifiers", None) or []
            if str(q).lower() in _INTERPOLATION
        ]
        found = []

        def visit(place, node, outer):
            nonlocal location
            kind, sizes = node.member_type, list(outer)
            while isinstance(kind, A.ArrayType):
                sizes.append(kind.size)
                kind = kind.element_type
            struct = self.structs.get(getattr(kind, "name", None))
            own = explicit_location(node)
            if own is not None:
                location = own
            if struct is not None:
                for inner in struct.members:
                    if sizes and explicit_location(inner) is not None:
                        self.refuse(place, "is an array whose members have locations")
                    visit((*place, inner.name), inner, sizes)
                return
            leaf = clone(node)
            if outer:
                for size in reversed(sizes):
                    kind = A.ArrayType(kind, clone(size))
                leaf.member_type = kind
            leaf.name = "_".join((prefix, *place[1:]))
            if location is not None:
                # The generator names it after its location; until then its name has to be different from the others.
                leaf.name = _unique(leaf.name, self.declared)
            leaf.attributes = [
                attribute
                for attribute in leaf.attributes or []
                if str(attribute.name).lower() != "location"
            ]
            held = {str(attribute.name).lower() for attribute in leaf.attributes}
            leaf.attributes += [
                clone(m) for m in modifiers if m.name.lower() not in held
            ]
            if qualifiers:
                already = list(getattr(leaf, "qualifiers", None) or [])
                leaf.qualifiers = already + [q for q in qualifiers if q not in already]
            if location is not None:
                leaf.attributes.append(
                    A.AttributeNode("location", [int_literal(location)])
                )
                location += location_span(leaf.member_type)
            places[place] = leaf.name
            found.append(leaf)

        visit((member.name,), member, [])
        return found

    # Uses -------------------------------------------------------------------------------------------------------
    def rewrite(self):
        functions = list(iter_functions(self.program))
        variables = {}
        for function in functions:
            for parameter in function.parameters or []:
                self.note(variables, parameter.name, parameter.param_type)
            for node in _walk(function.body):
                if isinstance(node, A.VariableNode):
                    self.note(variables, node.name, node.var_type)
        for function in functions:
            if function.body is not None:
                self.expressions(function.body, variables)

    def note(self, variables, name, kind):
        places = self.places.get(getattr(kind, "name", None))
        if places is not None:
            variables[name] = places

    def expressions(self, root, variables):
        stack = [root]
        while stack:
            node = stack.pop()
            for field, key in list(child_slots(node)):
                self.expression(node, field, key, variables, stack)

    def expression(self, node, field, key, variables, stack):
        """Rewrite the child of ``node`` when it is a place in an interface, or add it to the ``stack`` of others."""
        child = get_child(node, field, key)
        place, base, indices = [], child, []
        while isinstance(base, (A.MemberAccessNode, A.ArrayAccessNode)):
            if isinstance(base, A.ArrayAccessNode):
                indices.insert(0, base)
                base = base.array_expr
                continue
            place.insert(0, (base.member, base, indices))
            indices = []
            base = base.object_expr
        places = isinstance(base, A.IdentifierNode) and variables.get(base.name)
        if not places or not place:
            stack.append(child)
            return
        for _name, _node, held in place:
            for access in held:
                # An index can read the inputs as well.
                self.expression(access, "index_expr", None, variables, stack)
        path = tuple(name for name, _node, _indices in place)
        self.access(node, field, key, place, path, base, places)

    def access(self, node, field, key, place, path, base, places):
        """Replace the member access ``path`` of ``base``, with the indices between its members, that is in ``node``."""
        for count in range(len(path), 0, -1):
            name = places.get(path[:count])
            if name is None:
                continue
            replacement = A.MemberAccessNode(base, name)
            for _name, _node, indices in place[: count - 1]:
                for access in indices:
                    replacement = A.ArrayAccessNode(replacement, access.index_expr)
            replaced = place[count - 1][1]
            holder = (node, field, key)
            if place[count - 1][2]:
                holder = (place[count - 1][2][0], "array_expr", None)
            elif count < len(path):
                holder = (place[count][1], "object_expr", None)
            assert get_child(*holder) is replaced
            set_child(*holder, replacement)
            return
        if any(known[: len(path)] == path for known in places):
            self.refuse(path, "is used as a whole")


class _StructureSplit(_Split):
    """Splits structures with arrays alone, for the GLSL ES versions that have interface blocks."""

    def refuse(self, place, reason):
        raise ESStructureVaryingError(
            f"'{'.'.join(place)}' {reason}; GLSL ES has no stage input or output of a structure that contains an array, "
            "and its members cannot be declared one by one",
            target="gles",
        )

    def is_split(self, member):
        kind = getattr(member, "member_type", None)
        struct = self.structs.get(getattr(_element(kind), "name", None))
        return (
            struct is not None
            and _attribute(struct, _BLOCK) is None
            and explicit_location(member) is not None
            and (isinstance(kind, A.ArrayType) or self.has_array(struct))
        )

    def has_array(self, struct):
        kinds = [getattr(member, "member_type", None) for member in struct.members]
        return any(
            isinstance(kind, A.ArrayType)
            or (
                getattr(kind, "name", None) in self.structs
                and self.has_array(self.structs[kind.name])
            )
            for kind in kinds
        )


def _element(kind):
    while isinstance(kind, A.ArrayType):
        kind = kind.element_type
    return kind


def _walk(root):
    stack = [root] if root is not None else []
    while stack:
        node = stack.pop()
        yield node
        stack += [get_child(node, field, key) for field, key in child_slots(node)]
