"""Fragment inputs that functions interpolate, as variables of the stage, for GLSL and SPIR-V.

Both interpolate a global variable and take no parameter in its place. Where a function interpolates its parameter
(:mod:`.interpolated_inputs`), or the entry point a local that has the value of an input, the member of the entry
point's structure becomes a variable of the stage, ``vec2 v_uv @input @location(0);``, and the entry point takes the
other members in a structure without it::

    vec2 at_pulled(V v, uint s) { return interpolateAtSample(v_uv, int(s)) + v.uv; }

Each input keeps its location. GLSL joins the ones without a location by their names, so these keep their name, and a
variable of a function that would hide one gets another.
"""

from __future__ import annotations

from .. import ast as A
from .interpolated_inputs import InterpolatingEntry, assign, local_place
from .rewrite import clone
from .stage_varyings import (
    allocated_locations,
    explicit_location,
    is_linked_by_name,
    location_span,
    stages,
)
from .written_stage_inputs import _declared_names, _root_name, _walk

__all__ = [
    "GLSL_TARGETS",
    "SPIRV_TARGETS",
    "GlslEntry",
    "SpirvEntry",
]

GLSL_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
SPIRV_TARGETS = frozenset({"vulkan", "spirv", "spir-v"})


class SpirvEntry(InterpolatingEntry):
    """A fragment entry point whose functions interpolate variables of the stage."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.stage = next(
            (s for s in stages(self.program) if s.entry_point is self.function), None
        )
        self.variables = (
            {}
        )  # (parameter, path of members) -> name of the variable of the stage

    def is_needed(self, body):
        return self.stage is not None and self.indirect

    def is_direct(self, node, place, variant):
        # The generator interpolates a parameter of the entry point and a member of one.
        return (
            variant.original is None
            and len(place.steps) <= 1
            and not isinstance(node, A.ArrayAccessNode)
            and super().is_direct(node, place, variant)
        )

    def path(self, place):
        """The members that lead from the parameter to what becomes a variable of the stage."""
        kind, names = self.parameters[place.name].param_type, []
        for step in place.steps:
            struct = self.structs.get(getattr(kind, "name", None))
            if struct is None:
                break
            names.append(step)
            kind = next(m.member_type for m in struct.members if m.name == step)
        return tuple(names)

    def pulled(self, place):
        path = self.path(place)
        return local_place(self.stage_value(place.name, path), place.steps[len(path) :])

    def stage_value(self, name, path):
        """A read of the variable of the stage that the member at ``path`` of the input ``name`` becomes."""
        if (name, path) not in self.variables:
            self.variables[name, path] = self.variable_name(name, path)
        value = A.IdentifierNode(self.variables[name, path])
        value.is_stage_input = True
        return value

    def variable_name(self, name, path):
        return self.unique("_".join((name, *path)) if path else f"{name}_input")

    def location(self, holder, location):
        """The location to write on an input that the target would give ``location``."""
        return location

    # Declarations --------------------------------------------------------------------------------------------------

    def declare(self):
        before = []
        for name in dict.fromkeys(place.name for place in self.places):
            parameter, struct = self.parameters[name], self.struct_of(name)
            if struct is None:
                value = self.stage_value(name, ())
                self.declare_input(value.name, parameter, explicit_location(parameter))
                if value.name != name:
                    before.append(A.VariableNode(name, parameter.param_type, value))
                self.replace_parameter(name, [])
                continue
            before.append(A.VariableNode(name, parameter.param_type))
            located = allocated_locations(struct.members)
            paths = {path for other, path in self.variables if other == name}
            rest = []
            for member in struct.members:
                place, location = (member.name,), located.get(member.name)
                if place in paths:
                    before.append(self.stage_variable(name, place, member, location))
                elif any(path[0] == member.name for path in paths):
                    before += self.nested_variables(name, place, member, location)
                else:
                    rest.append(_located(member, self.location(member, location)))
                    value = local_place(A.IdentifierNode(self.taken[name]), place)
                    before.append(
                        assign(local_place(A.IdentifierNode(name), place), value)
                    )
            taken = []
            if rest:
                others = A.StructNode(self.unique(f"{struct.name}Others"), rest)
                self.insert_structure(struct, others)
                taken = [A.ParameterNode(self.taken[name], A.NamedType(others.name))]
            self.replace_parameter(name, taken)
        self.finish({})
        self.function.body.statements[:0] = before

    def nested_variables(self, name, place, member, location):
        """Variables of the stage for all innermost members of a structure in the interface, numbered as GLSL does."""
        own = explicit_location(member)
        location = location if own is None else own
        statements = []
        for inner in self.structs[member.member_type.name].members:
            own = explicit_location(inner)
            location = location if own is None else own
            path = (*place, inner.name)
            if getattr(inner.member_type, "name", None) in self.structs:
                statements += self.nested_variables(name, path, inner, location)
            else:
                statements.append(self.stage_variable(name, path, inner, location))
            location += location_span(inner.member_type)
        return statements

    def stage_variable(self, name, path, member, location):
        """Declare the variable for a member; returns the statement that reads it into the local ``name``."""
        value = self.stage_value(name, path)
        self.declare_input(value.name, member, self.location(member, location))
        return assign(local_place(A.IdentifierNode(name), path), value)

    def declare_input(self, name, holder, location):
        attributes = [
            A.AttributeNode("input"),
            *_located(holder, location).attributes,
            *(A.AttributeNode(q) for q in getattr(holder, "qualifiers", None) or []),
        ]
        declared = getattr(holder, "member_type", None) or holder.param_type
        self.stage.local_variables.append(
            A.VariableNode(name, declared, attributes=attributes)
        )

    def add_function(self, original, function):
        self.stage.local_functions.append(function)


class GlslEntry(SpirvEntry):
    """The same for GLSL, where a function reads the inputs of the entry point by their names already."""

    is_direct = InterpolatingEntry.is_direct

    def is_needed(self, body):
        # The generator reads a structure that the entry point uses as a whole into a local.
        self.indirect |= any(
            self.struct_of(place.name) and _is_used_whole(body, place.name)
            for place in self.places
        )
        return super().is_needed(body)

    def refuse(self, node, name, variant, reason):
        # GLSL's own interpolations name the inputs of functions that nothing passes them to.
        root = _root_name(node)
        hidden = _declared_names(variant.function)
        if variant.original is None:
            hidden -= set(self.parameters) - self.inner_names(variant.function)
        if root is None or root in hidden:
            super().refuse(node, name, variant, reason)

    def free_names(self, function):
        linked = set()
        for name, parameter in self.parameters.items():
            struct = self.struct_of(name)
            holders = [parameter] if struct is None else struct.members
            linked |= {holder.name for holder in holders if is_linked_by_name(holder)}
        hidden = self.inner_names(function)
        if function is self.function:
            hidden -= set(self.parameters)
        else:
            hidden |= {parameter.name for parameter in function.parameters or []}
        renames = {
            name: self.unique(f"{name}_value") for name in sorted(hidden & linked)
        }
        named = (A.IdentifierNode, A.VariableNode, A.ParameterNode)
        for node in [*(function.parameters or []), *_walk(function.body)]:
            if isinstance(node, named) and node.name in renames:
                node.name = renames[node.name]
        return renames

    def path(self, place):
        # A block stays a block, which GLSL interpolates the members of.
        return super().path(place)[:1]

    def variable_name(self, name, path):
        holder = self.parameters[name]
        if path:
            holder = next(m for m in self.struct_of(name).members if m.name == path[0])
        if is_linked_by_name(holder):
            return holder.name
        return super().variable_name(name, path)

    def location(self, holder, location):
        return None if is_linked_by_name(holder) else location


def _is_used_whole(body, name):
    """Whether ``body`` uses the structure ``name`` in another way than through its members."""
    members = {
        id(node.object_expr)
        for node in _walk(body)
        if isinstance(node, A.MemberAccessNode)
    }
    return any(
        isinstance(node, A.IdentifierNode)
        and node.name == name
        and id(node) not in members
        for node in _walk(body)
    )


def _located(member, location):
    """A copy of ``member`` that says its ``location``."""
    copied = clone(member)
    if location is not None and explicit_location(member) is None:
        number = A.LiteralNode(location, A.PrimitiveType("int"))
        copied.attributes = [
            *(member.attributes or []),
            A.AttributeNode("location", [number]),
        ]
    return copied
