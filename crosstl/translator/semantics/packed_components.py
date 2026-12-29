"""Stage inputs and outputs that share a location, for the targets that cannot place a value inside of one.

GLSL's ``layout(location = 0, component = 2)`` puts a value in the last lanes of a location that others use as well
(GLSL 4.60 section 4.4.1); SPIR-V has the same decoration. HLSL, Metal, WGSL and Slang name whole locations: two
members with one location were invalid or read each other's values, and a fragment output that starts at component 1
was written to component 0. :func:`pack_shared_locations` declares one vector for the location instead::

    vec2 a @location(0);                     ->  vec3 cgl_location_0 @location(0);
    float b @location(0) @component(2);
    input.b                                  ->  input.cgl_location_0.z

The lanes keep their places, so stages that use different parts of a location still agree. Lanes that no declaration
covers have no value in GLSL either. Arrays, matrices and 64-bit values stay as they are.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_definitions import value_spelling
from .hub_types import call_name, iter_structs, type_from_node
from .rewrite import call, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .stage_varyings import location_span

__all__ = ["pack_shared_locations"]

_TARGETS = frozenset({"directx", "hlsl", "metal", "wgsl", "webgpu", "slang", "rust"})
_LANES = "xyzw"
_SWIZZLES = (_LANES, "rgba", "stpq")


def _integer(attributes, name):
    for attribute in attributes or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            value = getattr((attribute.arguments or [None])[0], "value", None)
            text = str(value)
            return int(text) if text.isdigit() else None
    return None


class _Part:
    """The lanes of a location that one declaration covers."""

    def __init__(self, declaration, declared):
        attributes = declaration.attributes
        self.declaration = declaration
        self.name = declaration.name
        self.type_node = declared
        self.value = type_from_node(declared) if declared is not None else None
        self.first = _integer(attributes, "component") or 0
        self.packed = None

    @property
    def fits(self):
        value = self.value
        return (
            value is not None
            and not isinstance(self.type_node, (A.ArrayType, A.MatrixType))
            and value.kind in "fiu"
            and value.bits <= 32
            and self.first + value.lanes <= 4
        )

    @property
    def lanes(self):
        return _LANES[self.first : self.first + self.value.lanes]


def _block_locations(struct):
    """The location of each member of an interface block that declares the location it starts at."""
    location = _integer(struct.attributes, "location")
    if location is None:
        return {}
    locations = {}
    for member in struct.members or []:
        own = _integer(member.attributes, "location")
        location = location if own is None else own
        locations[id(member)] = location
        location += location_span(_member_type(member))
    return locations


def _groups(declarations, type_of, inherited):
    """The parts of each location that a component qualifier shares out, in the order of the declarations.

    ``inherited`` holds the locations of the declarations that a block gives theirs.
    """
    groups, qualified = {}, set()
    for declaration in declarations:
        attributes = getattr(declaration, "attributes", None)
        location = _integer(attributes, "location")
        if location is None:
            location = inherited.get(id(declaration))
        if location is None:
            continue
        directions = tuple(
            sorted({"in", "out"} & set(getattr(declaration, "qualifiers", None) or []))
        )
        key = (directions, location, _integer(attributes, "index") or 0)
        part = _Part(declaration, type_of(declaration))
        groups.setdefault(key, []).append(part)
        if part.first:
            qualified.add(key)
    return [
        (key, parts)
        for key, parts in groups.items()
        if key in qualified and _packs(parts)
    ]


def _packs(parts):
    if not all(part.fits for part in parts):
        return False
    lanes = "".join(part.lanes for part in parts)
    return (
        len(set(lanes)) == len(lanes)
        and len({part.value.scalar for part in parts}) == 1
    )


def _name(key, parts, names):
    """Name the vector of ``parts`` as nothing in ``names`` is."""
    _directions, location, index = key
    name = f"cgl_location_{location}" + (f"_{index}" if index else "")
    while name in names:
        name += "_"
    names.add(name)
    for part in parts:
        part.packed = name


def _declare(parts):
    """Turn the first declaration of ``parts`` into the vector of them all."""
    first = parts[0].declaration
    lanes = max(part.first + part.value.lanes for part in parts)
    declared = A.NamedType(value_spelling(parts[0].value.with_lanes(lanes)))
    first.name = parts[0].packed
    for field in ("member_type", "var_type", "vtype"):
        if hasattr(first, field):
            setattr(first, field, declared)
    first.attributes = [
        attribute
        for attribute in first.attributes
        if str(attribute.name).lower() != "component"
    ]


class _Uses(ScopedWalker):
    """Reads and writes the lanes of the packed vectors in place of the declarations they replace."""

    def __init__(self, program, members, variables, orders):
        super().__init__(program)
        self.members = members
        self.variables = variables
        self.orders = orders
        # Node id -> the node, which keeps the id its own, and the part it names.
        self.lanes = {}

    def visit_slots(self, node, slots):
        for field, key in slots:
            child = getattr(node, field) if key is None else get_child(node, field, key)
            if isinstance(child, A.IdentifierNode) and child.name in self.variables:
                part = self.variables[child.name]
                if self.scope.lookup(child.name) is part.type_node:
                    set_child(node, field, key, self._named(part.packed, part))
        if isinstance(node, A.MemberAccessNode):
            self._member(node)
        elif isinstance(node, A.ArrayAccessNode):
            self._element(node)
        elif isinstance(node, A.FunctionCallNode):
            order = self.orders.get(call_name(node))
            if order is not None and len(node.arguments or []) == order.count:
                node.arguments[:] = order.packed(node.arguments)

    def _named(self, name, part):
        return self._swizzle(A.MemberAccessNode(A.IdentifierNode(name), ""), part)

    def _swizzle(self, node, part):
        node.member = part.lanes
        self.lanes[id(node)] = (node, part)
        return node

    def _part(self, node):
        return self.lanes.get(id(node), (None, None))[1]

    def _element(self, node):
        part = self._part(node.array_expr)
        if part is None:
            return
        # ``v.yz[i]`` is no variable in Metal and WGSL.
        if part.first:
            offset = A.LiteralNode(part.first, A.PrimitiveType("int"))
            set_child(
                node, "index_expr", None, A.BinaryOpNode(node.index_expr, "+", offset)
            )
        set_child(node, "array_expr", None, node.array_expr.object_expr)

    def _member(self, node):
        part = self._part(node.object_expr)
        if part is not None:
            letters = next(
                (names for names in _SWIZZLES if set(node.member) <= set(names)), None
            )
            if letters is not None:
                node.member = "".join(
                    _LANES[part.first + letters.index(letter)] for letter in node.member
                )
                set_child(node, "object_expr", None, node.object_expr.object_expr)
            return
        struct = getattr(self.scope._object_type(node), "name", None)
        part = self.members.get(struct, {}).get(node.member)
        if part is not None:
            packed = A.MemberAccessNode(node.object_expr, part.packed)
            set_child(node, "object_expr", None, packed)
            self._swizzle(node, part)


class _Order:
    """The arguments of a structure's constructor, before and after its members are packed."""

    def __init__(self, members, groups):
        self.count = len(members)
        self.groups = {
            id(parts[0].declaration): [
                (part, position)
                for part in parts
                for position, member in enumerate(members)
                if member is part.declaration
            ]
            for _key, parts in groups
        }
        self.members = members
        self.gone = {
            id(part.declaration) for _key, parts in groups for part in parts[1:]
        }

    def packed(self, arguments):
        found = []
        for position, member in enumerate(self.members):
            if id(member) in self.gone:
                continue
            group = self.groups.get(id(member))
            found.append(
                arguments[position] if group is None else self._vector(group, arguments)
            )
        return found

    @staticmethod
    def _vector(group, arguments):
        lane, values = 0, []
        for part, position in sorted(group, key=lambda entry: entry[0].first):
            zero = call(value_spelling(part.value.scalar), [_zero()])
            values += [zero] * (part.first - lane)
            values.append(arguments[position])
            lane = part.first + part.value.lanes
        scalar = group[0][0].value.scalar
        return call(value_spelling(scalar.with_lanes(lane)), values)


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("int"))


def pack_shared_locations(program, target) -> None:
    """Declare one vector for the values that share a location of ``program``'s stages."""
    if str(target or "").lower() not in _TARGETS or not getattr(
        program, "stages", None
    ):
        return
    holders = [(struct, "members", _member_type) for struct in iter_structs(program)]
    holders.append((program, "global_variables", parameter_type))
    for stage in program_stages(program):
        holders.append((stage, "local_variables", parameter_type))
    members, orders, variables, found = {}, {}, {}, []
    names = {variable.name for variable in program.global_variables or []}
    for holder, field, type_of in holders:
        listed = list(getattr(holder, field, None) or [])
        is_struct = isinstance(holder, A.StructNode)
        inherited = _block_locations(holder) if is_struct else {}
        groups = _groups(listed, type_of, inherited)
        if not groups:
            continue
        taken = {member.name for member in listed} if is_struct else names
        for key, parts in groups:
            _name(key, parts, taken)
        parts = {part.name: part for _key, group in groups for part in group}
        if is_struct:
            members[holder.name] = parts
            orders[holder.name] = _Order(listed, groups)
        else:
            variables.update(parts)
        found.append((holder, field, groups))
    if not found:
        return
    _Uses(program, members, variables, orders).run_program()
    for holder, field, groups in found:
        gone = {id(part.declaration) for _key, parts in groups for part in parts[1:]}
        kept = [item for item in getattr(holder, field) if id(item) not in gone]
        for _key, parts in groups:
            _declare(parts)
        getattr(holder, field)[:] = kept
        if isinstance(holder, A.StructNode):
            _inherit_locations(holder)


def _inherit_locations(block):
    """Drop the locations of an interface block's members that follow from the location of the block."""
    start = _integer(block.attributes, "location")
    for member in block.members or []:
        location = _integer(member.attributes, "location")
        if start is None or location not in (None, start):
            return
        start += location_span(_member_type(member))
    for member in block.members or []:
        member.attributes = [
            attribute
            for attribute in member.attributes or []
            if str(attribute.name).lower() != "location"
        ]


def _member_type(member):
    declared = getattr(member, "member_type", None)
    return declared if declared is not None else parameter_type(member)
