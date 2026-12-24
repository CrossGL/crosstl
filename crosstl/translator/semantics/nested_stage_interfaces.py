"""Vertex and fragment interfaces whose structure contains another structure, for targets that take no such nesting.

HLSL and Slang collect the semantics of a stage interface through any depth of structures::

    struct Attr { float2 uv : TEXCOORD0; };
    struct VsOut { Attr a; float4 pos : SV_Position; };

A Metal ``[[stage_in]]`` structure, a WGSL entry point structure and a GLSL or SPIR-V location hold scalars and
vectors, not structures with semantics of their own. For those targets :func:`flatten_nested_stage_interfaces` gives
each vertex and fragment entry point a structure with one member per innermost member (``VsOutInterface { uv; pos; }``).
An input is copied into the declared structure at the start of the body, and an output out of it at every ``return``,
so the rest of the program is unchanged.

A structure that is both a vertex shader's input and an input or output between stages gets a second structure too on
GLSL and Metal: a vertex attribute and a varying are declared differently there.

A semantic on the outer member numbers the inner ones in order, as in HLSL: ``Attr a : TEXCOORD2`` puts the first
member at ``TEXCOORD2`` and the next at ``TEXCOORD3``. An interpolation modifier there applies to each of them. An array
of structures, and an outer semantic over a matrix or an array, take several locations per member and are refused.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..stage_utils import normalize_stage_name
from .compute_entry_values import _unique
from .hub_types import call_name, type_from_node
from .rewrite import child_slots, clone, get_child, set_child
from .written_stage_inputs import (
    _declared_names,
    _entries,
    _function_stage,
    _global_names,
    _walk,
)

__all__ = ["NestedStageInterfaceError", "flatten_nested_stage_interfaces"]

# Targets that read semantics through nested structures themselves, and CrossGL, which carries them.
_NESTING_TARGETS = frozenset(
    {
        "cgl",
        "crossgl",
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "slang",
    }
)
# Targets that declare a vertex attribute and a varying of the same structure differently.
_ROLE_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl", "metal"})
_STAGES = frozenset({"vertex", "fragment"})
_OUTPUT_QUALIFIERS = frozenset({"out", "inout"})
_MODIFIERS = frozenset(
    {
        "flat",
        "nointerpolation",
        "linear",
        "smooth",
        "noperspective",
        "centroid",
        "sample",
        "precise",
        "invariant",
    }
)


class NestedStageInterfaceError(TranslationDiagnostic):
    """A stage interface with a nested structure whose members have no single location each."""

    code = f"{CODE_PREFIX}nested-stage-interface-unsupported"


def flatten_nested_stage_interfaces(program, target) -> None:
    """Give the vertex and fragment entry points of ``program`` structures without nested ones, for ``target``."""
    target = str(target or "").lower()
    if target in _NESTING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    interfaces = _Interfaces(program, target)
    for function, _functions, structs in _entries(program):
        if _stage(program, function) in _STAGES and function.body is not None:
            interfaces.flatten(function, structs)
    interfaces.release_members()


def _stage(program, function):
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        if getattr(stage, "entry_point", None) is function:
            return normalize_stage_name(getattr(stage, "stage", None))
    return _function_stage(function)


def _names(node):
    names = {str(name).lower() for name in getattr(node, "qualifiers", None) or []}
    return names | {
        str(attribute.name).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


class _Interfaces:
    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.used = _global_names(program)
        self.flat = (
            {}
        )  # Structure name -> (flat structure name, [(flat member name, path)])
        self.visited = {}
        self.vertex_inputs = {
            getattr(parameter.param_type, "name", None)
            for function, _functions, structs in _entries(program)
            if _stage(program, function) == "vertex"
            for parameter in function.parameters or []
            if not _names(parameter) & _OUTPUT_QUALIFIERS
            and getattr(parameter.param_type, "name", None) in structs
        }
        self.called = {
            call_name(node)
            for function, functions, _structs in _entries(program)
            for candidate in [function, *functions]
            for node in _walk(candidate.body)
            if isinstance(node, A.FunctionCallNode)
        }

    # Structures --------------------------------------------------------------

    def nested(self, type_node, structs):
        """The structure ``type_node`` names if it contains a structure."""
        struct = structs.get(getattr(type_node, "name", None))
        if struct is None or not isinstance(type_node, A.NamedType):
            return None
        return struct if any(_inner(m, structs)[0] for m in struct.members) else None

    def shared(self, type_node, structs):
        """The structure ``type_node`` names if a vertex shader takes it as its input too.

        GLSL and Metal declare the two roles of a member differently: an attribute, and a varying that both stages name.
        """
        name = getattr(type_node, "name", None)
        if self.target not in _ROLE_TARGETS or name not in self.vertex_inputs:
            return None
        return structs.get(name) if isinstance(type_node, A.NamedType) else None

    def leaves(self, struct, structs, path=(), modifiers=(), semantic=None):
        """``(path, member, attributes)`` for each innermost member of ``struct``."""
        self.visited[id(struct)] = struct
        found = []
        for member in struct.members:
            inner, is_array = _inner(member, structs)
            place = (*path, member.name)
            own = list(member.attributes or [])
            if inner is None:
                if semantic is not None:
                    value = type_from_node(member.member_type)
                    if value is None:
                        self.refuse(place, "is not a scalar or a vector")
                    own = [a for a in own if not _is_semantic(a)] + [semantic.take()]
                held = {str(attribute.name).lower() for attribute in own}
                own += [clone(m) for m in modifiers if m.name.lower() not in held]
                found.append((place, member, own))
                continue
            if is_array:
                self.refuse(place, "is an array of structures")
            outer = next((a for a in own if _is_semantic(a)), None)
            found += self.leaves(
                inner,
                structs,
                place,
                (*(a for a in own if a.name.lower() in _MODIFIERS), *modifiers),
                semantic or (outer and _Numbered(outer)),
            )
        return found

    def refuse(self, place, reason):
        raise NestedStageInterfaceError(
            f"the stage interface member {'.'.join(place)} {reason}, which takes more than one location; declare its "
            "members in the interface structure itself",
            target=self.target,
        )

    def flat_struct(self, struct, structs):
        if struct.name in self.flat:
            return self.flat[struct.name]
        name = _unique(f"{struct.name}Interface", self.used)
        taken, members, places = set(), [], []
        leaves = self.leaves(struct, structs)
        last = [place[-1] for place, _member, _attributes in leaves]
        for place, member, attributes in leaves:
            short = last.count(place[-1]) == 1
            flat_name = _unique(place[-1] if short else "_".join(place), taken)
            copied = clone(member)
            copied.name = flat_name
            copied.attributes = [clone(attribute) for attribute in attributes]
            copied.default_value = None
            members.append(copied)
            places.append((flat_name, place))
        self._insert_after(struct, A.StructNode(name, members))
        self.flat[struct.name] = (name, places)
        return self.flat[struct.name]

    def _insert_after(self, struct, flat):
        stages = getattr(self.program, "stages", None) or {}
        holders = [self.program.structs]
        holders += [
            getattr(stage, "local_structs", None) or []
            for stage in (stages.values() if isinstance(stages, dict) else stages)
        ]
        for holder in holders:
            for index, candidate in enumerate(holder):
                if candidate is struct:
                    holder.insert(index + 1, flat)
                    return

    def release_members(self):
        """Remove the semantics of the structures that were flattened, where no entry point takes them any more."""
        taken = {
            getattr(kind, "name", None)
            for function, _functions, _structs in _entries(self.program)
            for kind in [
                function.return_type,
                *(parameter.param_type for parameter in function.parameters or []),
            ]
        }
        for struct in self.visited.values():
            if struct.name not in taken:
                for member in struct.members:
                    member.attributes = []

    # Entry points ------------------------------------------------------------

    def only_reads_members(self, function, parameter, structs):
        """Whether ``parameter`` is an input of a structure without nesting that is only used through its members."""
        if self.nested(parameter.param_type, structs) or (
            _names(parameter) & _OUTPUT_QUALIFIERS
        ):
            return False
        uses = members = 0
        for node in _walk(function.body):
            if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
                uses += 1
            if isinstance(node, A.MemberAccessNode) and (
                isinstance(node.object_expr, A.IdentifierNode)
                and node.object_expr.name == parameter.name
            ):
                members += 1
        return uses == members

    def flatten(self, function, structs):
        returned = self.nested(function.return_type, structs) or self.shared(
            function.return_type, structs
        )
        vertex = _stage(self.program, function) == "vertex"
        parameters = [
            (parameter, struct)
            for parameter in function.parameters or []
            if (
                struct := self.nested(parameter.param_type, structs)
                or (
                    None
                    if vertex and not _names(parameter) & _OUTPUT_QUALIFIERS
                    else self.shared(parameter.param_type, structs)
                )
            )
        ]
        if (returned is None and not parameters) or function.name in self.called:
            return
        locals_used = self.used | _declared_names(function)
        before, after = [], []
        for parameter, struct in parameters:
            name, declared = parameter.name, parameter.param_type
            qualifiers = _names(parameter)
            index = function.parameters.index(parameter)
            replacements = []
            if self.only_reads_members(function, parameter, structs):
                # The members of the second structure have the same names.
                parameter.param_type = A.NamedType(self.flat_struct(struct, structs)[0])
                continue
            before.append(A.VariableNode(name, declared))
            if "out" not in qualifiers:
                flat, places = self.flat_struct(struct, structs)
                parameter.name = _unique(f"{name}_interface", locals_used)
                parameter.param_type = A.NamedType(flat)
                parameter.qualifiers = [
                    q for q in parameter.qualifiers if str(q).lower() != "inout"
                ]
                replacements.append(parameter)
                before += _copies(name, parameter.name, places, inward=True)
            if qualifiers & _OUTPUT_QUALIFIERS:
                # One output parameter per member, the form every generator takes.
                for place, member, attributes in self.leaves(struct, structs):
                    output = _unique("_".join((name, *place)), locals_used)
                    replacements.append(
                        A.ParameterNode(
                            output,
                            clone(member.member_type),
                            attributes=[clone(attribute) for attribute in attributes],
                            qualifiers=["out"],
                        )
                    )
                    after.append(
                        _assign(A.IdentifierNode(output), _member(name, place))
                    )
            function.parameters[index : index + 1] = replacements
        body = function.body
        if returned is not None:
            flat, places = self.flat_struct(returned, structs)
            value = _unique("stage_value", locals_used)
            output = _unique("stage_output", locals_used)
            declared = function.return_type
            function.return_type = A.NamedType(flat)

            def leave(node):
                source, statements = value, []
                if isinstance(node.value, A.IdentifierNode):
                    source = node.value.name
                else:
                    statements.append(
                        A.VariableNode(value, clone(declared), node.value)
                    )
                statements.append(A.VariableNode(output, A.NamedType(flat)))
                statements += _copies(source, output, places, inward=False)
                statements += [clone(statement) for statement in after]
                statements.append(A.ReturnNode(A.IdentifierNode(output)))
                return statements

            _replace_returns(body, leave)
        elif after:
            _replace_returns(
                body, lambda node: [*(clone(statement) for statement in after), node]
            )
            if not isinstance((body.statements or [None])[-1], A.ReturnNode):
                body.statements += [clone(statement) for statement in after]
        body.statements[:0] = before


class _Numbered:
    """The consecutive semantics that one on a structure gives its members."""

    def __init__(self, attribute):
        self.attribute = attribute
        self.next = 0

    def take(self):
        attribute = clone(self.attribute)
        if attribute.name.lower() == "location":
            first = int(attribute.arguments[0].value)
            attribute.arguments = [
                A.LiteralNode(first + self.next, A.PrimitiveType("int"))
            ]
        else:
            base, first = re.fullmatch(r"(.*?)(\d*)", attribute.name).groups()
            attribute.name = f"{base}{int(first or 0) + self.next}"
        self.next += 1
        return attribute


def _is_semantic(attribute):
    name = str(attribute.name).lower()
    if name == "location":
        return len(attribute.arguments or []) == 1 and isinstance(
            attribute.arguments[0], A.LiteralNode
        )
    return not attribute.arguments and name not in _MODIFIERS


def _inner(member, structs):
    """The structure ``member`` holds, or ``None``, and whether it holds an array of them."""
    kind, is_array = member.member_type, False
    while isinstance(kind, A.ArrayType):
        kind, is_array = kind.element_type, True
    return structs.get(getattr(kind, "name", None)), is_array


def _member(local, place):
    value = A.IdentifierNode(local)
    for name in place:
        value = A.MemberAccessNode(value, name)
    return value


def _assign(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _copies(local, interface, places, inward):
    statements = []
    for flat_name, place in places:
        flat, nested = _member(interface, (flat_name,)), _member(local, place)
        statements.append(_assign(nested, flat) if inward else _assign(flat, nested))
    return statements


def _replace_returns(node, leave):
    """Replace every ``return`` below ``node`` by the statements ``leave`` makes of it."""
    if isinstance(node, A.LambdaNode):
        return
    statements = getattr(node, "statements", None)
    if isinstance(statements, list):
        for index in range(len(statements) - 1, -1, -1):
            if isinstance(statements[index], A.ReturnNode):
                statements[index : index + 1] = leave(statements[index])
            else:
                _replace_returns(statements[index], leave)
        return
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.ReturnNode):
            set_child(node, field, key, A.BlockNode(leave(child)))
        else:
            _replace_returns(child, leave)
