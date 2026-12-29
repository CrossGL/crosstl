"""The fragment inputs that a shader interpolates itself, found through its functions.

``interpolateAtCentroid(uv)``, ``interpolateAtSample(uv, i)`` and ``interpolateAtOffset(uv, offset)`` read a fragment
input at another place of the pixel (GLSL 4.60 section 8.13.2, HLSL's ``EvaluateAttribute...`` functions). HLSL lets a
function interpolate its own parameter when that is an input, ``float2 at(PSInput v, uint i) { return
EvaluateAttributeAtSample(v.uv, i); }``, and a local that has the value of one. In GLSL, SPIR-V and Metal the operand is
the input itself.

:class:`InterpolatingEntry` follows the inputs of a fragment entry point into the functions that it calls. A function
that interpolates is copied for each input that its calls name, and the copy names that input. How the entry point then
declares it is up to the target: :mod:`.pulled_inputs` for Metal, :mod:`.interpolated_stage_variables` for GLSL and SPIR-V.

A ``flat`` input has one value in the whole triangle, so interpolating it reads it: DXC refuses to interpolate it.
"""

from __future__ import annotations

from typing import NamedTuple

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, type_from_node
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .written_stage_inputs import _declared_names, _root_name, _walk, _written_names

__all__ = [
    "INTERPOLATIONS",
    "FlatEntry",
    "InterpolatedValueError",
    "InterpolatingEntry",
    "assign",
    "function_lists",
    "local_place",
    "qualifiers",
]

INTERPOLATIONS = frozenset(
    {"interpolateAtCentroid", "interpolateAtSample", "interpolateAtOffset"}
)
_OUTPUT_QUALIFIERS = frozenset({"out", "inout"})


class InterpolatedValueError(TranslationDiagnostic):
    """An interpolation of a value that is no input of the fragment shader."""

    code = f"{CODE_PREFIX}interpolated-value-unsupported"


class _Place(NamedTuple):
    """A part of the entry point's parameter ``name``: the members and the array elements that lead to it."""

    name: str
    steps: tuple = ()


class _Copied(NamedTuple):
    """A part of a local that :mod:`.nested_stage_interfaces` fills from the flat structure ``name``."""

    name: str
    members: tuple  # (path in the local, member of the flat structure)
    path: tuple = ()

    def step(self, step):
        path = (*self.path, step)
        for inner, member in self.members:
            if inner == path:
                return _Place(self.name, (member,))
        is_held = any(inner[: len(path)] == path for inner, _member in self.members)
        return self._replace(path=path) if is_held else None


class _Variant:
    """A copy of a function for the inputs that its parameters stand for."""

    def __init__(self, function, original=None):
        self.function = function
        self.original = original
        self.calls = []
        self.pulled = []  # Entry parameters that it gets to interpolate them.
        self.read = (
            []
        )  # Entry parameters that it reads by their own name, as GLSL's functions do.
        self.interpolates = (
            False  # Whether it interpolates an input, or calls a function that does.
        )


def qualifiers(node):
    names = {str(name).lower() for name in getattr(node, "qualifiers", None) or []}
    return names | {
        str(attribute.name).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


def function_lists(program):
    stages = getattr(program, "stages", None) or {}
    for owner in (program, *stages.values()):
        for field in ("functions", "local_functions"):
            functions = getattr(owner, field, None)
            if isinstance(functions, list):
                yield functions


def local_place(value, steps):
    """The member or element of the expression ``value`` that ``steps`` lead to."""
    for step in steps:
        value = (
            A.ArrayAccessNode(value, A.LiteralNode(step, A.PrimitiveType("int")))
            if isinstance(step, int)
            else A.MemberAccessNode(value, step)
        )
    return value


def assign(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _writes(body, name):
    """How many statements of ``body`` write the variable ``name`` or a part of it."""
    return sum(
        isinstance(node, A.AssignmentNode) and _root_name(node.target) == name
        for node in _walk(body)
    )


def _components(kind, step):
    """The type of the components that ``step`` chooses from a vector of the type ``kind``, or ``None``."""
    vector = type_from_node(kind)
    if vector is None or vector.lanes == 1:
        return None
    count = 1 if isinstance(step, int) else len(step)
    element = A.PrimitiveType({16: "half", 64: "double"}.get(vector.bits, "float"))
    return element if count == 1 else A.VectorType(element, count)


class InterpolatingEntry:
    """The rewrite of one fragment entry point and of the functions that it calls."""

    is_passed = (
        False  # Whether functions get the input that they interpolate as a parameter.
    )
    keeps_calls = False  # Whether the target interpolates parameters, so that only flat inputs matter.
    takes_index = (
        True  # Whether the input may be an element of an array at a computed index.
    )

    def __init__(self, target, program, function, functions, structs, names):
        self.target = target
        self.program = program
        self.function = function
        self.functions = [f for f in functions if f is not function]
        self.structs = structs
        self.names = names
        written = _written_names(function.body, self.by_name(functions))
        self.parameters = {
            parameter.name: parameter
            for parameter in function.parameters or []
            if not qualifiers(parameter) & _OUTPUT_QUALIFIERS
            and parameter.name not in written
        }
        self.taken = {name: self.unique(f"{name}_pulled") for name in self.parameters}
        self.places = {}  # Interpolated place -> None
        self.variants = {}
        self.originals = []
        self.declared = []  # The structures that got a second one.
        self.flat = (
            False  # Whether an interpolation of a flat input became a read of it.
        )
        self.indirect = (
            False  # Whether an input is interpolated through a parameter or a local.
        )
        self.uses = self.functions_that_use_inputs()

    @staticmethod
    def by_name(functions):
        found = {}
        for function in functions:
            found.setdefault(function.name, []).append(function)
        return found

    def unique(self, base):
        name, number = base, 2
        while name in self.names:
            name, number = f"{base}_{number}", number + 1
        self.names.add(name)
        return name

    def functions_that_use_inputs(self):
        """The names of the functions that interpolate or read an input by its own name, also through others."""
        calls = {}
        found = set()
        for function in self.functions:
            free = set(self.parameters) - _declared_names(function)
            for node in _walk(function.body):
                if isinstance(node, A.FunctionCallNode):
                    calls.setdefault(function.name, set()).add(call_name(node))
                elif isinstance(node, A.IdentifierNode) and node.name in free:
                    found.add(function.name)
        found |= {name for name, called in calls.items() if called & INTERPOLATIONS}
        while True:
            more = {name for name, called in calls.items() if called & found} - found
            if not more:
                return found
            found |= more

    def run(self):
        """Rewrite the entry point; returns the functions that got a copy."""
        body = self.function.body
        self.function.body = clone(body)
        self.free_names(self.function)
        places = {
            name: _Place(name)
            for name in self.parameters
            if name not in self.inner_names(self.function)
        }
        self.rewrite(self.function, places, _Variant(self.function))
        if not self.is_needed(body):
            self.function.body = body
            return []
        self.declare()
        return self.originals

    @staticmethod
    def inner_names(function):
        return {n.name for n in _walk(function.body) if isinstance(n, A.VariableNode)}

    # What a target does --------------------------------------------------------------------------------------------

    def is_needed(self, body):
        """Whether the target cannot interpolate the inputs of the entry point, which had ``body``, as they are."""
        return bool(self.places)

    def free_names(self, function):
        """Rename the variables of ``function`` that would hide an input; returns the new names."""
        return {}

    def pulled(self, place):
        """The expression that names the input at ``place``."""
        raise NotImplementedError

    def interpolation(self, name):
        """The function that interpolates as ``name`` does."""
        return name

    def refuse(self, node, name, variant, reason):
        """Refuse the interpolation ``name`` of ``node`` in the function of ``variant`` for a target that lacks it."""
        raise InterpolatedValueError(
            f"{name} in function '{variant.function.name}' {reason}", target=self.target
        )

    def declare(self):
        """Declare the inputs in :attr:`places`, and the copies of the functions."""
        raise NotImplementedError

    def add_function(self, original, function):
        for functions in function_lists(self.program):
            for index, candidate in enumerate(functions):
                if candidate is original:
                    functions.insert(index + 1, function)
                    return

    # Functions -----------------------------------------------------------------------------------------------------

    def rewrite(self, function, places, variant):
        """Rewrite the interpolations and the calls below ``function``, whose names in ``places`` are inputs."""
        places = {**places, **self.copies_of_inputs(function, places)}
        self.visit(function.body, places, variant)

    def copies_of_inputs(self, function, places):
        """The locals of ``function`` that keep the value of an input: ``float2 uv = input.uv;``."""
        declared = [n for n in _walk(function.body) if isinstance(n, A.VariableNode)]
        declared.sort(key=lambda node: isinstance(node.initial_value, A.IdentifierNode))
        written = _written_names(function.body, self.by_name(self.functions))
        names = [node.name for node in declared]
        found = {}
        for node in declared:
            copied = getattr(node, "interface_copy", None)
            if copied is not None and names.count(node.name) == 1:
                name, members, count = copied
                if name in places and _writes(function.body, node.name) == count:
                    found[node.name] = _Copied(name, tuple(members.items()))
                continue
            place = self.place(node.initial_value, {**places, **found})
            if place and names.count(node.name) == 1 and node.name not in written:
                found[node.name] = place
        return found

    def visit(self, node, places, variant):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            if isinstance(child, A.FunctionCallNode):
                new = self.rewritten_call(child, places, variant)
                if new is not None:
                    set_child(node, field, key, new)
                    child = new
            elif isinstance(child, A.IdentifierNode):
                self.note_read(child, places, variant)
            self.visit(child, places, variant)

    def note_read(self, node, places, variant):
        """Note that a function reads an input of the entry point by its name."""
        if (
            not getattr(node, "is_stage_input", False)
            and variant.original is not None
            and places.get(node.name) == _Place(node.name)
            and node.name not in _declared_names(variant.function)
            and node.name not in variant.read
        ):
            variant.read.append(node.name)

    def rewritten_call(self, node, places, variant):
        name = call_name(node)
        arguments = list(node.arguments or [])
        if getattr(node, "is_interpolated", False):
            return None
        if name in INTERPOLATIONS and arguments:
            place, index, chosen = self.interpolant(arguments[0], places)
            if place is None and not self.keeps_calls:
                reason = "reads a value that is no input of the fragment shader, or one that the shader writes"
                self.refuse(arguments[0], name, variant, reason)
            if place is None:
                return None
            if self.is_flat(place):
                self.flat = True
                return arguments[0]
            if self.keeps_calls:
                return None
            if index is not None and not self.takes_index:
                reason = "reads an array of inputs at an index that is not a constant"
                self.refuse(arguments[0], name, variant, reason)
            self.places[place] = None
            variant.interpolates = True
            if self.is_passed and place.name not in variant.pulled:
                variant.pulled.append(place.name)
            if not self.is_direct(arguments[0], place, variant):
                self.indirect = True
            value, kind = self.pulled(place), self.type_at(place)
            if index is not None:
                value, kind = A.ArrayAccessNode(value, index), kind.element_type
            pulled = call(self.interpolation(name), [value, *arguments[1:]])
            pulled.expression_type, pulled.is_interpolated = kind, True
            return chosen(pulled)
        if name in self.uses:
            self.pass_inputs(node, name, arguments, places, variant)
        return None

    def called(self, name, arguments, places):
        """The function that a call of ``name`` runs, and what its names stand for, or ``None`` twice."""
        found = [
            function
            for function in self.functions
            if function.name == name
            and function.body is not None
            and len(function.parameters or []) == len(arguments)
        ]
        if len(found) > 1:
            found = [f for f in found if self.takes(f, arguments, places)]
        if len(found) != 1:
            return None, None
        original = found[0]
        own = _declared_names(original)
        written = _written_names(original.body, self.by_name(self.functions))
        inner = {
            parameter.name: place
            for parameter, argument in zip(original.parameters or [], arguments)
            if not qualifiers(parameter) & _OUTPUT_QUALIFIERS
            and parameter.name not in written
            and (place := self.place(argument, places))
        }
        inner.update({n: _Place(n) for n in self.parameters if n not in own})
        return original, inner

    def pass_inputs(self, node, name, arguments, places, caller):
        """Let ``node`` call the copy of its function for the inputs that it passes."""
        original, inner = self.called(name, arguments, places)
        if original is None:
            return
        key = (id(original), tuple(sorted(inner.items(), key=repr)))
        variant = self.variants.get(key)
        if variant is None:
            copied = clone(original)
            copied.parameters = [clone(p) for p in original.parameters or []]
            renames = self.free_names(copied)
            inner = {renames.get(name, name): place for name, place in inner.items()}
            variant = self.variants[key] = _Variant(copied, original)
            self.rewrite(copied, inner, variant)
        if not variant.interpolates and not variant.read:
            return
        caller.interpolates |= variant.interpolates
        variant.calls.append(node)
        for kind in ("pulled", "read"):
            wanted = getattr(caller, kind)
            wanted += [n for n in getattr(variant, kind) if n not in wanted]
        node.arguments = [
            *arguments,
            *(A.IdentifierNode(self.taken[name]) for name in variant.pulled),
            *(A.IdentifierNode(name) for name in variant.read),
        ]
        node.args = node.arguments

    def takes(self, function, arguments, places):
        """Whether the parameters of ``function`` have the types of the inputs among ``arguments``."""
        for parameter, argument in zip(function.parameters or [], arguments):
            place = self.place(argument, places)
            if place is None or isinstance(place, _Copied):
                continue
            given, declared = self.type_at(place), parameter.param_type
            if getattr(given, "name", None) != getattr(declared, "name", None) or (
                type_from_node(given) != type_from_node(declared)
            ):
                return False
        return True

    def finish(self, types):
        """Declare the copies of the functions, with the parameters that their calls pass."""
        for variant in self.variants.values():
            if not variant.calls:
                continue
            function = variant.function
            function.name = self.unique(f"{variant.original.name}_pulled")
            function.parameters += [
                A.ParameterNode(self.taken[name], types[name], qualifiers=["inout"])
                for name in variant.pulled
            ]
            function.parameters += [
                A.ParameterNode(name, self.parameters[name].param_type)
                for name in variant.read
            ]
            if hasattr(function, "params"):
                function.params = function.parameters
            for node in variant.calls:
                node.function = node.name = A.IdentifierNode(function.name)
            self.originals.append(variant.original)
            self.add_function(variant.original, function)

    # Inputs --------------------------------------------------------------------------------------------------------

    def is_direct(self, node, place, variant):
        """Whether ``node`` names the input at ``place`` by the entry point's own parameter."""
        function = variant.function
        hidden = (
            self.inner_names(function)
            if variant.original is None
            else _declared_names(function)
        )
        return _root_name(node) == place.name and place.name not in hidden

    def place(self, node, places):
        """The part of an input that the expression ``node`` names, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            return places.get(node.name)
        if isinstance(node, A.MemberAccessNode):
            outer, step = self.place(node.object_expr, places), node.member
        elif isinstance(node, A.ArrayAccessNode):
            outer = self.place(node.array_expr, places)
            step = getattr(node.index_expr, "value", None)
            step = int(step) if str(step).isdigit() else None
        else:
            return None
        if outer is None or step is None:
            return None
        if isinstance(outer, _Copied):
            return outer.step(step)
        inner = _Place(outer.name, (*outer.steps, step))
        return inner if self.type_at(inner) is not None else None

    def interpolant(self, node, places):
        """The input that an interpolation of ``node`` reads, a computed index into it, and what the result goes through.

        ``interpolateAtCentroid(v.colour.rgb)`` interpolates ``v.colour`` and takes three components of the result.
        """
        place = self.place(node, places)
        if isinstance(place, _Copied):
            return None, None, None
        if place is not None:
            if type_from_node(self.type_at(place)) is None:
                return None, None, None
            count = len(place.steps)
            while count:
                outer = self.type_at(_Place(place.name, place.steps[: count - 1]))
                if _components(outer, place.steps[count - 1]) is None:
                    break
                count -= 1
            chosen = place.steps[count:]
            whole = _Place(place.name, place.steps[:count])
            return whole, None, lambda value: local_place(value, chosen)
        if isinstance(node, A.ArrayAccessNode):
            outer = self.place(node.array_expr, places)
            if isinstance(outer, _Place) and isinstance(
                self.type_at(outer), A.ArrayType
            ):
                return outer, node.index_expr, lambda value: value
            place, index, chosen = self.interpolant(node.array_expr, places)
            return (
                place,
                index,
                lambda value: A.ArrayAccessNode(chosen(value), node.index_expr),
            )
        if isinstance(node, A.MemberAccessNode):
            place, index, chosen = self.interpolant(node.object_expr, places)
            return (
                place,
                index,
                lambda value: A.MemberAccessNode(chosen(value), node.member),
            )
        return None, None, None

    def holders(self, place):
        """The parameter and the members that lead to ``place``, the last one first, and the type there."""
        parameter = self.parameters[place.name]
        found, kind = [parameter], parameter.param_type
        for step in place.steps:
            chosen = _components(kind, step)
            if chosen is not None or isinstance(step, int):
                is_array = isinstance(kind, A.ArrayType)
                kind = kind.element_type if is_array else chosen
                continue
            struct = self.structs.get(getattr(kind, "name", None))
            member = next(
                (m for m in getattr(struct, "members", ()) if m.name == step), None
            )
            if member is None:
                return found, None
            found.insert(0, member)
            kind = member.member_type
        return found, kind

    def type_at(self, place):
        return self.holders(place)[1]

    def struct_of(self, name):
        """The structure of the parameter ``name``, or ``None`` for another type."""
        return self.structs.get(getattr(self.parameters[name].param_type, "name", None))

    def is_flat(self, place):
        return any(
            {"flat", "nointerpolation"} & qualifiers(holder)
            for holder in self.holders(place)[0]
        )

    def insert_structure(self, struct, new):
        """Declare the structure ``new`` after ``struct``."""
        stages = getattr(self.program, "stages", None) or {}
        self.structs[new.name] = new
        for owner in (self.program, *stages.values()):
            for field in ("structs", "local_structs"):
                structs = getattr(owner, field, None) or []
                for index, candidate in enumerate(structs):
                    if candidate is struct:
                        structs.insert(index + 1, new)
                        return
        self.program.structs.append(new)

    def replace_parameter(self, name, replacements):
        """Put ``replacements`` in the place of the entry point's parameter ``name``."""
        parameters = []
        for parameter in self.function.parameters:
            is_replaced = parameter is self.parameters[name]
            parameters += replacements if is_replaced else [parameter]
        self.function.parameters = parameters
        if hasattr(self.function, "params"):
            self.function.params = parameters


class FlatEntry(InterpolatingEntry):
    """An entry point for a target that interpolates parameters itself, but no flat ones."""

    keeps_calls = True

    def is_needed(self, body):
        return self.flat

    def pass_inputs(self, node, name, arguments, places, caller):
        original, inner = self.called(name, arguments, places)
        if original is not None and id(original) not in self.variants:
            self.variants[id(original)] = None
            self.rewrite(original, inner, _Variant(original))

    def declare(self):
        """Every other interpolation stays."""
