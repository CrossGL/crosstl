"""Fragment inputs that Metal interpolates on demand.

Metal has GLSL's ``interpolateAt...`` functions as methods of the input, which the entry point's ``[[stage_in]]``
structure then declares as ``interpolant<float2, interpolation::perspective> uv`` instead of ``float2 uv``::

    struct FragmentInputPulled { interpolant<float2, interpolation::perspective> uv [[user(locn0)]]; ... };

    fragment float4 shade(FragmentInputPulled input_pulled [[stage_in]]) {
      FragmentInput input;
      input.uv = input_pulled.uv.interpolate_at_center();
      ... input_pulled.uv.interpolate_at_sample(i) ...

So :func:`interpolate_inputs` gives such an entry point a second structure, whose interpolated members are marked, and
copies it into the declared one at the start of the body, each member from the place that its ``centroid`` or ``sample``
names. The rest of the program reads the copy. A function that interpolates gets the second structure by reference.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .interpolated_inputs import (
    INTERPOLATIONS,
    FlatEntry,
    InterpolatingEntry,
    assign,
    function_lists,
    local_place,
    qualifiers,
)
from .interpolated_stage_variables import (
    GLSL_TARGETS,
    SPIRV_TARGETS,
    GlslEntry,
    SpirvEntry,
)
from .rewrite import call, clone
from .written_stage_inputs import _declared_names, _entries, _global_names, _walk

__all__ = ["PULLS", "interpolate_inputs"]

# CrossGL function -> the one that the Metal generator writes as a method of an ``interpolant``.
_METHODS = {
    "interpolateAtCentroid": "cgl_pull_at_centroid",
    "interpolateAtSample": "cgl_pull_at_sample",
    "interpolateAtOffset": "cgl_pull_at_offset",
}
PULLS = frozenset({"cgl_pull_at_center", *_METHODS.values()})

_SAMPLE_INDICES = frozenset({"gl_sampleid", "sv_sampleindex", "sample_id"})


def interpolate_inputs(program, target) -> None:
    """Give ``target`` the inputs that fragment entry points of ``program`` interpolate in a form that it takes."""
    target = str(target or "").lower()
    if target in ("cgl", "crossgl") or not isinstance(program, A.ShaderNode):
        return
    if not any(_interpolates(function) for function in iter_functions(program)):
        return
    names = _global_names(program)
    for function in iter_functions(program):
        names |= _declared_names(function)
    kind = FlatEntry
    if target == "metal":
        kind = _MetalEntry
    elif target in GLSL_TARGETS:
        kind = GlslEntry
    elif target in SPIRV_TARGETS:
        kind = SpirvEntry
    copied, declared = [], []
    for function, functions, structs in _entries(program, {"fragment"}):
        if function.body is not None:
            entry = kind(target, program, function, functions, dict(structs), names)
            copied += entry.run()
            declared += entry.declared
    _drop_uncalled(program, copied)
    _release_members(program, declared)


def _interpolates(function):
    return any(
        isinstance(node, A.FunctionCallNode) and call_name(node) in INTERPOLATIONS
        for node in _walk(function.body)
    )


def _drop_uncalled(program, functions):
    """Remove those of ``functions``, whose calls name a copy now, that nothing calls any more."""
    called = {
        call_name(node)
        for function in iter_functions(program)
        if not any(function is other for other in functions)
        for node in _walk(function.body)
        if isinstance(node, A.FunctionCallNode)
    }
    dropped = {id(function) for function in functions if function.name not in called}
    for holder in function_lists(program):
        holder[:] = [f for f in holder if id(f) not in dropped]


def _release_members(program, structs):
    """Remove what links the members of ``structs`` to another stage where no entry point takes the structure now."""
    taken = {
        getattr(kind, "name", None)
        for function, _functions, _structs in _entries(program)
        for kind in [
            function.return_type,
            *(parameter.param_type for parameter in function.parameters or []),
        ]
    }
    for struct in structs:
        if struct.name not in taken:
            for member in struct.members:
                member.attributes = []


class _MetalEntry(InterpolatingEntry):
    """A fragment entry point with ``interpolant`` members in its ``[[stage_in]]`` structure."""

    is_passed = True
    # The structure has one member for each element of an array.
    takes_index = False

    def interpolation(self, name):
        return _METHODS[name]

    def pulled(self, place):
        steps = place.steps
        if self.struct_of(place.name) is None:
            steps = (place.name, *steps)
        return self.member(place.name, steps)

    def member(self, name, steps):
        """The member with an interpolant for ``steps`` into the input ``name``."""
        value = A.IdentifierNode(self.taken[name])
        for step in _member_names(steps):
            value = A.MemberAccessNode(value, step)
        return value

    def declare(self):
        self.sample = None
        types, before = {}, []
        for name in dict.fromkeys(place.name for place in self.places):
            parameter, struct = self.parameters[name], self.struct_of(name)
            paths = [place.steps for place in self.places if place.name == name]
            before.append(A.VariableNode(name, parameter.param_type))
            skipped = 0
            if struct is None:
                # An input that is no structure becomes the one member of a new one.
                attributes = [A.AttributeNode(q) for q in parameter.qualifiers or []]
                attributes = [*(parameter.attributes or []), *attributes]
                member = A.StructMemberNode(
                    name, parameter.param_type, attributes=attributes
                )
                struct = A.StructNode(f"{self.function.name}_{name}", [member])
                paths = [(name, *steps) for steps in paths]
                skipped = 1
            before += self.copies(name, struct, paths, skipped)
            types[name] = A.NamedType(self.structure(struct, paths).name)
            self.replace_parameter(
                name, [A.ParameterNode(self.taken[name], types[name])]
            )
        self.finish(types)
        self.function.body.statements[:0] = before

    def structure(self, struct, paths):
        """Declare a copy of ``struct`` whose members at ``paths`` are interpolants."""
        self.declared.append(struct)
        members = []
        for member in struct.members:
            inner = [path[1:] for path in paths if path[0] == member.name]
            held = self.structs.get(getattr(member.member_type, "name", None))
            if inner and held is None:
                members += _interpolants(member)
                continue
            copied = clone(member)
            if inner:
                copied.member_type = A.NamedType(self.structure(held, inner).name)
            members.append(copied)
        new = A.StructNode(self.unique(f"{struct.name}Pulled"), members)
        new.holds_interpolants = True
        new.attributes = list(getattr(struct, "attributes", None) or [])
        self.insert_structure(struct, new)
        return new

    def copies(self, name, struct, paths, skipped, steps=()):
        """The statements that read each member of the input ``name`` into the local of its declared type.

        The local of an input that is no structure lacks the first step, which is the member of the new structure.
        """
        statements = []
        for member in struct.members:
            inner = [path[1:] for path in paths if path[0] == member.name]
            held = self.structs.get(getattr(member.member_type, "name", None))
            place = (*steps, member.name)
            if inner and held is not None:
                statements += self.copies(name, held, inner, skipped, place)
                continue
            count = None
            if isinstance(member.member_type, A.ArrayType):
                count = int(member.member_type.size.value)
            for index in [None] if count is None else range(count):
                whole = place if index is None else (*place, index)
                statements.append(
                    assign(
                        local_place(A.IdentifierNode(name), whole[skipped:]),
                        self.value(member, name, whole, bool(inner)),
                    )
                )
        return statements

    def value(self, member, name, steps, is_pulled):
        """The value of an input where the program does not interpolate it itself."""
        if not is_pulled:
            return local_place(A.IdentifierNode(self.taken[name]), steps)
        arguments, kind = [self.member(name, steps)], "center"
        words = " ".join(qualifiers(member)).replace("_", " ").split()
        if "centroid" in words:
            kind = "centroid"
        elif "sample" in words:
            kind = "sample"
            arguments.append(A.IdentifierNode(self.sample_index()))
        read = call(f"cgl_pull_at_{kind}", arguments)
        declared = member.member_type
        if isinstance(declared, A.ArrayType):
            declared = declared.element_type
        read.expression_type = declared
        return read

    def sample_index(self):
        """The entry point's parameter with the number of the sample that it runs for."""
        if self.sample is None:
            for parameter in self.function.parameters:
                if qualifiers(parameter) & _SAMPLE_INDICES:
                    self.sample = parameter.name
                    return self.sample
            self.sample = self.unique("sample_index")
            self.function.parameters.append(
                A.ParameterNode(
                    self.sample,
                    A.PrimitiveType("uint"),
                    attributes=[A.AttributeNode("gl_SampleID")],
                )
            )
        return self.sample


def _interpolants(member):
    """The members that Metal interpolates for ``member``: one for each element of an array."""
    count, kind = None, member.member_type
    if isinstance(kind, A.ArrayType):
        count, kind = int(kind.size.value), kind.element_type
    stated = " ".join(qualifiers(member)).replace("no_perspective", "noperspective")
    found = []
    for index in [None] if count is None else range(count):
        copied = clone(member)
        copied.member_type = kind
        copied.interpolant = (
            "no_perspective" if "noperspective" in stated else "perspective"
        )
        copied.attributes = [
            a for a in member.attributes or [] if not _is_interpolation(str(a.name))
        ]
        if index is not None:
            copied.name = f"{member.name}_{index}"
            copied.varying_offset = index
        found.append(copied)
    return found


def _is_interpolation(name):
    """Whether the attribute ``name`` says how, or where in the pixel, an input is interpolated."""
    return any(
        word in name.lower()
        for word in ("perspective", "centroid", "center", "smooth", "linear")
    ) or name.lower() in ("flat", "sample", "nointerpolation")


def _member_names(steps):
    """The members of a structure with interpolants on the way of ``steps``: an array has one for each element."""
    names = []
    for step in steps:
        if isinstance(step, int):
            names[-1] = f"{names[-1]}_{step}"
        else:
            names.append(step)
    return names
