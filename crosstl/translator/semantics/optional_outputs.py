"""Outputs that a stage has only while a function constant is true.

``float d [[depth(any), function_constant(MOVES_DEPTH)]]`` in MSL (specification, section 5.8.1.4) is an output that the
stage does not have where ``MOVES_DEPTH`` is false: the fragment keeps the depth that the rasterizer gave it. The other
targets have each declared output in every variant, and a depth that was never written is undefined there.
:func:`settle_optional_outputs` drops the condition and writes what the pipeline takes without the output::

    if (!MOVES_DEPTH) { result.d = gl_FragCoord.z; }
    return result;

The value without the output is the rasterizer's depth, every sample of the mask, a point size of 1, a distance of 0
inside the clipping volume, and layer and viewport 0. A colour or a varying that the stage does not have is one that
the host and the next stage do not read.

Two outputs can share a place when no variant has both, ``[[depth(less)]]`` with one constant and ``[[depth(any)]]``
with another. The entry point then returns a structure of its own, with one member for them::

    ShadedOutput result_output;
    result_output.d = LESS ? result.less : ANY ? result.any : gl_FragCoord.z;

Direct3D reads the second source of dual-source blending from render target 1, so there it shares the place of an
output for colour attachment 1. A pipeline that blends two sources has only one attachment.
"""

from __future__ import annotations

from .. import ast as A
from .blend_sources import SHARED_BLEND_SOURCE, colour_attachment
from .compute_entry_values import _unique
from .fragment_positions import _release_semantics
from .hub_types import type_from_node
from .nested_stage_interfaces import _stage_lookup
from .rewrite import child_slots, clone, get_child, set_child
from .written_stage_inputs import _declared_names, _entries, _global_names

__all__ = ["settle_optional_outputs"]

_KEEPING = frozenset({"", "cgl", "crossgl", "metal"})
_HLSL = frozenset({"directx", "hlsl"})
_STAGES = frozenset({"vertex", "fragment"})
_CONDITION = "function_constant"
_DEPTH_LAYOUTS = frozenset({"depth_any", "depth_greater", "depth_less"})


def settle_optional_outputs(program, target) -> None:
    """Give the outputs of ``program`` that depend on a function constant a value for ``target`` where it is false."""
    target = str(target or "").lower()
    if target in _KEEPING or not isinstance(program, A.ShaderNode):
        return
    conditional = [
        struct
        for struct in _structures(program)
        if any(_condition(member) is not None for member in struct.members or [])
    ]
    if not conditional:
        return
    stage_of = _stage_lookup(program)
    used, merged = None, {}
    for function, _functions, structs in _entries(program, _STAGES):
        struct = structs.get(getattr(function.return_type, "name", None))
        if not any(struct is known for known in conditional) or not isinstance(
            function.body, A.BlockNode
        ):
            continue
        used = _global_names(program) if used is None else used
        stage = stage_of(function)
        if struct.name not in merged:
            groups = _shared_places(struct, target) if stage == "fragment" else []
            merged[struct.name] = (
                _merged_structure(program, struct, groups, used) if groups else None
            )
        _Returns(function, struct, merged[struct.name], stage, used).rewrite()
    _release_semantics(
        program, {name: found for name, found in merged.items() if found}
    )
    for struct in _structures(program):
        for member in struct.members or []:
            member.attributes = [
                attribute
                for attribute in getattr(member, "attributes", None) or []
                if str(attribute.name).lower() != _CONDITION
            ]


def _structures(program):
    stages = getattr(program, "stages", None) or {}
    holders = [program.structs or []]
    holders += [
        getattr(stage, "local_structs", None) or []
        for stage in (stages.values() if isinstance(stages, dict) else stages)
    ]
    return [
        struct
        for holder in holders
        for struct in holder
        if isinstance(struct, A.StructNode)
    ]


def _names(node):
    return {
        str(attribute.name).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


def _condition(member):
    """The expression that says whether a stage has ``member``, or ``None`` for one that is always there."""
    for attribute in getattr(member, "attributes", None) or []:
        arguments = attribute.arguments or []
        if str(attribute.name).lower() == _CONDITION and len(arguments) == 1:
            return arguments[0]
    return None


def _absent_value(member, stage):
    """What the pipeline takes when the stage has no output ``member``, or ``None`` where nothing reads it."""
    names = _names(member)
    if stage == "fragment":
        if "gl_fragdepth" in names:
            return A.MemberAccessNode(A.IdentifierNode("gl_FragCoord"), "z")
        if "gl_samplemask" in names:
            return A.LiteralNode(0xFFFFFFFF, A.PrimitiveType("uint"))
        return None
    if "gl_pointsize" in names:
        return A.LiteralNode(1.0, A.PrimitiveType("float"))
    if names & {"gl_layer", "gl_viewportindex"}:
        kind = type_from_node(member.member_type)
        return A.LiteralNode(
            0, A.PrimitiveType("int" if kind and kind.kind == "i" else "uint")
        )
    if "gl_clipdistance" in names:
        return A.LiteralNode(0.0, A.PrimitiveType("float"))
    return None


def _shared_places(struct, target):
    """The groups of members that a pipeline puts in one place, where all but one have a condition."""
    places = {}
    for member in struct.members:
        names = _names(member)
        if "gl_fragdepth" in names:
            places.setdefault("depth", []).append(member)
        elif target in _HLSL and colour_attachment(member) is not None:
            second = "index" in names and _index(member) == 1
            place = colour_attachment(member) + second
            places.setdefault(place, []).append(member)
    return [
        group
        for group in places.values()
        if len(group) > 1
        and sum(_condition(member) is None for member in group) < 2
        and _common_type(group) is not None
    ]


def _index(member):
    for attribute in member.attributes:
        if str(attribute.name).lower() == "index" and len(attribute.arguments) == 1:
            return getattr(attribute.arguments[0], "value", None)
    return None


def _common_type(group):
    """The widest type of the members, or ``None`` when they do not hold the same kind of number."""
    types = [type_from_node(member.member_type) for member in group]
    if any(
        t is None or t.kind != types[0].kind or t.bits != types[0].bits for t in types
    ):
        return None
    return max(zip((t.lanes for t in types), group), key=lambda pair: pair[0])[1]


def _merged_structure(program, struct, groups, used):
    """``(structure, groups)``: a copy of ``struct`` with the first member of each group in the place of them all."""
    merged = clone(struct)
    merged.name = _unique(f"{struct.name}Output", used)
    copies = dict(zip((member.name for member in struct.members), merged.members))
    for group in groups:
        first = copies[group[0].name]
        first.member_type = clone(_common_type(group).member_type)
        names = [_names(member) for member in group]
        if "gl_fragdepth" in names[0]:
            promises = [found & _DEPTH_LAYOUTS for found in names]
            if any(promise != promises[0] for promise in promises):
                first.attributes = [
                    attribute
                    for attribute in first.attributes
                    if str(attribute.name).lower() not in _DEPTH_LAYOUTS
                ]
        else:
            attachment = colour_attachment(group[0]) + (_index(group[0]) == 1)
            first.attributes = [
                A.AttributeNode(
                    "location", [A.LiteralNode(attachment, A.PrimitiveType("int"))]
                )
            ]
            if any(_index(member) == 1 for member in group):
                first.annotations[SHARED_BLEND_SOURCE] = True
        for member in group[1:]:
            merged.members.remove(copies[member.name])
    stages = getattr(program, "stages", None) or {}
    holders = [program.structs]
    holders += [
        getattr(stage, "local_structs", None) or []
        for stage in (stages.values() if isinstance(stages, dict) else stages)
    ]
    for holder in holders:
        for index, candidate in enumerate(holder):
            if candidate is struct:
                holder.insert(index + 1, merged)
                return merged, groups
    raise AssertionError(f"structure {struct.name} is declared nowhere")


class _Returns:
    """Rewrites what one entry point returns."""

    def __init__(self, function, struct, merged, stage, used):
        self.function = function
        self.struct = struct
        self.merged = merged
        self.stage = stage
        self.names = used | _declared_names(function)
        self.locals = _declared_names(function) - {
            parameter.name for parameter in function.parameters or []
        }

    def rewrite(self):
        if self.merged is not None:
            self.function.return_type = A.NamedType(self.merged[0].name)
        self._statements(self.function.body)

    def _statements(self, node):
        if isinstance(node, A.BlockNode):
            node.statements = [
                statement
                for child in node.statements or []
                for statement in (
                    self._returned(child)
                    if isinstance(child, A.ReturnNode) and child.value is not None
                    else [child]
                )
            ]
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ReturnNode):
                if isinstance(node, A.BlockNode) or child.value is None:
                    continue
                statements = self._returned(child)
                if statements != [child]:
                    set_child(node, field, key, A.BlockNode(statements))
            elif isinstance(child, A.ASTNode) and not isinstance(child, A.LambdaNode):
                self._statements(child)

    def _returned(self, node):
        before = []
        value = node.value
        if not (isinstance(value, A.IdentifierNode) and value.name in self.locals):
            name = _unique("stage_result", self.names)
            before.append(A.VariableNode(name, A.NamedType(self.struct.name), value))
            value = A.IdentifierNode(name)
        if self.merged is not None:
            return [*before, *self._merged(value.name)]
        for member in self.struct.members:
            condition, absent = _condition(member), _absent_value(member, self.stage)
            if condition is not None and absent is not None:
                before.append(
                    A.IfNode(
                        A.UnaryOpNode("!", clone(condition)),
                        A.BlockNode(_assignments(value.name, member, absent)),
                    )
                )
        node.value = value
        return [*before, node] if before else [node]

    def _merged(self, name):
        structure, groups = self.merged
        result = _unique(f"{name}_output", self.names)
        statements = [A.VariableNode(result, A.NamedType(structure.name))]
        shared = {group[0].name: group for group in groups}
        for member in structure.members:
            group = shared.get(member.name) or [
                next(m for m in self.struct.members if m.name == member.name)
            ]
            statements.append(
                _assign(result, member.name, self._chosen(name, member, group))
            )
        return [*statements, A.ReturnNode(A.IdentifierNode(result))]

    def _chosen(self, name, member, group):
        """The value of the member of ``group`` that the variant has, as the type of ``member``."""
        always = [m for m in group if _condition(m) is None]
        value = self._read(name, member, always[0]) if always else None
        if value is None:
            value = _absent_value(group[0], self.stage)
        for candidate in reversed(group):
            condition = _condition(candidate)
            if condition is None:
                continue
            read = self._read(name, member, candidate)
            value = (
                read
                if value is None
                else A.TernaryOpNode(clone(condition), read, value)
            )
        return value

    @staticmethod
    def _read(name, member, candidate):
        read = A.MemberAccessNode(A.IdentifierNode(name), candidate.name)
        wide = type_from_node(member.member_type)
        own = type_from_node(candidate.member_type)
        if wide is None or own is None or wide.lanes == own.lanes:
            return read
        zeros = [
            A.LiteralNode(0, A.PrimitiveType("int"))
            for _ in range(wide.lanes - own.lanes)
        ]
        return A.ConstructorNode(clone(member.member_type), [read, *zeros])


def _assignments(name, member, value):
    """The statements that write ``value`` to ``member`` of ``name``, or to each element of an array."""
    if not isinstance(member.member_type, A.ArrayType):
        return [_assign(name, member.name, value)]
    size = getattr(member.member_type, "size", None)
    size = getattr(size, "value", size)
    place = A.MemberAccessNode(A.IdentifierNode(name), member.name)
    return [
        A.ExpressionStatementNode(
            A.AssignmentNode(
                A.ArrayAccessNode(
                    clone(place), A.LiteralNode(index, A.PrimitiveType("int"))
                ),
                clone(value),
            )
        )
        for index in range(size if isinstance(size, int) else 0)
    ]


def _assign(name, member, value):
    return A.ExpressionStatementNode(
        A.AssignmentNode(A.MemberAccessNode(A.IdentifierNode(name), member), value)
    )
