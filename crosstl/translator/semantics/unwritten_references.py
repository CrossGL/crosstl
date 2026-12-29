"""Reference parameters that no call writes, passed by value to SPIR-V functions.

SPIR-V output writes a function with an ``inout`` parameter into each of its callers, because a pointer to a part of a
variable cannot be passed on. Metal's methods all take the structure they belong to in that way::

    float GlobalContext__mx_square(inout GlobalContext self, float x) { return x * x; }

so a shader of a few hundred lines whose methods call each other became hundreds of thousands of instructions. A
parameter that is only read is the same as a copy of its argument, unless another reference changes the argument during
the call. :func:`pass_unwritten_references_by_value` takes ``inout`` from such parameters, and the function is called.

A parameter keeps its reference where

* the function writes it, takes its address, or passes it on to a function that does or to a built-in function that is
  not known to only read,
* a call passes the same variable to another reference parameter that is written, or changes it in another argument,
* its argument is not a variable of the calling function: other functions can change those of the module, and other
  invocations those in ``threadgroup`` and ``device`` memory,
* its type is not plain data, or has large arrays, which are not worth a copy for each call.
"""

from __future__ import annotations

from .. import ast as A
from .compute_entry_values import _is_plain_type
from .constant_reference_layouts import stage_entry_ids
from .hub_types import call_name, is_pure_callee, iter_functions, iter_structs
from .intrinsic_named_functions import RESOURCE_BUILTIN_NAMES
from .memory_places import literal_int, root_name
from .rewrite import iter_subtree_nodes
from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = ["pass_unwritten_references_by_value"]

TARGETS = frozenset({"spirv", "vulkan"})
_WRITTEN = frozenset({"out", "inout"})
_PRIVATE = frozenset({"inout", "thread", "const", "in", "function"})
_LOCAL = frozenset({"", "const", "thread", "let", "var", "mut", "function", "private"})
_WRITING_OPERATORS = frozenset({"++", "--", "&"})
_MOST_ARRAY_ELEMENTS = 64
# Built-in functions beside those of ``is_pure_callee`` that write none of their arguments.
_READING = frozenset(
    "all any bitCount bitfieldExtract bitfieldInsert bitfieldReverse buffer_load buffer_store cross dFdx dFdxCoarse "
    "dFdxFine dFdy dFdyCoarse dFdyFine determinant equal faceforward findLSB findMSB fwidth fwidthCoarse fwidthFine "
    "greaterThan greaterThanEqual inverse isfinite isinf isnan isnormal length_squared lessThan lessThanEqual "
    "matrixCompMult not notEqual outerProduct packHalf2x16 packSnorm2x16 packSnorm4x8 packUnorm2x16 packUnorm4x8 "
    "reflect refract transpose unpackHalf2x16 unpackSnorm2x16 unpackSnorm4x8 unpackUnorm2x16 unpackUnorm4x8".split()
)
_OPERATIONS = (
    A.AtomicOpNode,
    A.BufferOpNode,
    A.CooperativeMatrixOpNode,
    A.LambdaNode,
    A.MeshOpNode,
    A.PointerAccessNode,
    A.PointerReinterpretNode,
    A.RayQueryOpNode,
    A.RayTracingOpNode,
    A.SyncNode,
)


def _words(values):
    return {str(getattr(value, "name", value)).lower() for value in values or []}


def _qualifiers(node):
    return _words(getattr(node, "qualifiers", None)) | _words(
        getattr(node, "resource_qualifiers", None)
    )


def _is_reference(parameter):
    return bool(_WRITTEN & _qualifiers(parameter)) or isinstance(
        parameter.param_type, (A.PointerType, A.ReferenceType)
    )


class _Function:
    """The functions of one name and number of parameters, whose calls are not told apart."""

    def __init__(self, functions):
        self.functions = functions
        parameters = list(zip(*(function.parameters or [] for function in functions)))
        self.references = {
            position
            for position, overloads in enumerate(parameters)
            if any(map(_is_reference, overloads))
        }


class _References:
    def __init__(self, program):
        self.structs = {s.name: s for s in iter_structs(program)}
        self.names = set()
        self.groups = {}
        entries = stage_entry_ids(program)
        for function in iter_functions(program):
            self.names.add(function.name)
            key = (function.name, len(function.parameters or []))
            self.groups.setdefault(key, []).append(function)
        self.groups = {key: _Function(found) for key, found in self.groups.items()}
        self.candidates = {
            (key, position)
            for key, group in self.groups.items()
            for position in group.references
            if all(
                id(function) not in entries and self._takes_copy(function, position)
                for function in group.functions
            )
        }
        self.written = {
            (key, position)
            for key, group in self.groups.items()
            for position in group.references
        } - self.candidates
        self.shared = set()  # Those whose argument others can change.
        self.passed = {}  # (callee, position) -> the callers' parameters it is given
        self.pairs = set()  # (callee, two positions) that a call gives one variable
        # (caller, two positions) -> the (callee, two positions) it passes them to
        self.forwarded = {}
        # (parameter, the one of a call in another argument, the caller's parameters that have to be one variable)
        self.disturbed = set()

    def _takes_copy(self, function, position):
        parameter = function.parameters[position]
        return (
            "inout" in _qualifiers(parameter)
            and _qualifiers(parameter) <= _PRIVATE
            and _words(parameter.attributes) <= {"maybe_unused"}
            and not any(
                getattr(other, "default_value", None) is not None
                for other in function.parameters
            )
            and not isinstance(function.return_type, (A.PointerType, A.ReferenceType))
            and _is_plain_type(parameter.param_type, self.structs)
            and self._array_elements(parameter.param_type) <= _MOST_ARRAY_ELEMENTS
        )

    def _array_elements(self, type_node):
        """How many elements the arrays in a type have, where those of a fixed size are known."""
        if isinstance(type_node, A.ArrayType):
            size = literal_int(type_node.size)
            if size is None:
                return _MOST_ARRAY_ELEMENTS + 1
            return size * max(1, self._array_elements(type_node.element_type))
        struct = self.structs.get(getattr(type_node, "name", None))
        return sum(
            self._array_elements(member.member_type)
            for member in getattr(struct, "members", None) or []
            if hasattr(member, "member_type")
        )

    # What the functions do -----------------------------------------------------------------------------------------

    def read(self):
        for key, group in self.groups.items():
            for function in group.functions:
                if function.body is not None:
                    self._read_function(key, group, function)

    def _read_function(self, key, group, function):
        own = {
            parameter.name: position
            for position, parameter in enumerate(function.parameters or [])
        }
        parameters = {
            name: (key, at) for name, at in own.items() if at in group.references
        }
        local = {
            parameter.name
            for position, parameter in enumerate(function.parameters or [])
            if position not in group.references and _qualifiers(parameter) <= _PRIVATE
        }
        body = function.body
        nodes = [
            node
            for root in (body if isinstance(body, list) else [body])
            for node in iter_subtree_nodes(root)
        ]
        for node in nodes:
            if isinstance(node, A.VariableNode):
                if node.name in parameters:  # The two are not told apart below.
                    self.written.add(parameters[node.name])
                if _words(getattr(node, "qualifiers", None)) <= _LOCAL:
                    local.add(node.name)

        def write(expression):
            place = parameters.get(root_name(expression))
            if place is not None:
                self.written.add(place)

        for node in nodes:
            if isinstance(node, A.AssignmentNode):
                write(node.target)
            elif isinstance(node, A.UnaryOpNode):
                if str(node.operator) in _WRITING_OPERATORS:
                    write(node.operand)
            elif isinstance(node, A.VariableNode):
                if isinstance(node.var_type, (A.PointerType, A.ReferenceType)):
                    write(node.initial_value)
            elif isinstance(node, _OPERATIONS):
                for inner in iter_subtree_nodes(node):
                    write(inner)
            elif isinstance(node, A.FunctionCallNode):
                self._read_call(key, node, parameters, local, write)

    def _read_call(self, caller, call, parameters, local, write):
        arguments = list(call.arguments or [])
        callee = (call_name(call), len(arguments))
        group = self.groups.get(callee)
        if group is None:
            if not self._only_reads(call):
                for node in iter_subtree_nodes(call):
                    write(node)
            for position in INTRINSIC_OUTPUT_ARGUMENTS.get(callee[0], ()):
                if position < len(arguments):
                    write(arguments[position])
            return
        roots = {}
        for position in group.references:
            argument = arguments[position]
            root = roots[position] = root_name(argument)
            place = (callee, position)
            if root in parameters:
                self.passed.setdefault(place, set()).add(parameters[root])
            elif root not in local and not self._is_value(argument):
                self.shared.add(place)
            if root is not None:
                for other in arguments[:position] + arguments[position + 1 :]:
                    self._read_other_argument(caller, place, root, parameters, other)
        ordered = sorted(roots)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1 :]:
                left, right = roots[first], roots[second]
                if left is None or right is None:
                    continue
                if left == right:
                    self.pairs.add((callee, first, second))
                elif left in parameters and right in parameters:
                    ends = sorted((parameters[left][1], parameters[right][1]))
                    self.forwarded.setdefault((caller, *ends), set()).add(
                        (callee, first, second)
                    )

    def _read_other_argument(self, caller, place, root, parameters, argument):
        """Note what in another ``argument`` of a call can change the variable ``root`` that ``place`` is given."""

        def same(expression):
            """Whether the two are one variable: ``True``, ``False`` or the caller's parameters that decide it."""
            name = root_name(expression)
            if name == root:
                return True
            if name in parameters and root in parameters:
                return (
                    caller,
                    *sorted((parameters[name][1], parameters[root][1])),
                )
            return False

        def note(expression, written=None):
            pair = same(expression)
            if pair:
                self.disturbed.add((place, written, None if pair is True else pair))

        for node in iter_subtree_nodes(argument):
            if isinstance(node, A.AssignmentNode):
                note(node.target)
            elif isinstance(node, A.UnaryOpNode):
                if str(node.operator) in _WRITING_OPERATORS:
                    note(node.operand)
            elif isinstance(node, _OPERATIONS):
                for inner in iter_subtree_nodes(node):
                    note(inner)
            elif isinstance(node, A.FunctionCallNode):
                given = list(node.arguments or [])
                callee = (call_name(node), len(given))
                group = self.groups.get(callee)
                if group is not None:
                    for position in group.references:
                        note(given[position], (callee, position))
                    continue
                if not self._only_reads(node):
                    for inner in iter_subtree_nodes(node):
                        note(inner)
                for position in INTRINSIC_OUTPUT_ARGUMENTS.get(callee[0], ()):
                    if position < len(given):
                        note(given[position])

    @staticmethod
    def _is_value(argument):
        """Whether ``argument`` is a value of its own, such as the result of a call."""
        return isinstance(
            argument, (A.FunctionCallNode, A.ConstructorNode, A.LiteralNode)
        )

    def _only_reads(self, call):
        name = call_name(call)
        return isinstance(name, str) and (
            name in _READING
            or name in RESOURCE_BUILTIN_NAMES
            or name in INTRINSIC_OUTPUT_ARGUMENTS
            or name not in self.names
            and (name in self.structs or is_pure_callee(name))
        )

    # What follows --------------------------------------------------------------------------------------------------

    def _spread(self, places, edges):
        """``places`` with all that ``edges`` lead to from them."""
        pending = list(places)
        while pending:
            for place in edges.get(pending.pop(), ()):
                if place not in places:
                    places.add(place)
                    pending.append(place)

    def kept(self):
        """The parameters that have to stay references."""
        self._spread(self.written, self.passed)
        self._spread(self.pairs, self.forwarded)
        given = {}
        for callee, callers in self.passed.items():
            for caller in callers:
                given.setdefault(caller, set()).add(callee)
        self._spread(self.shared, given)
        kept = self.written | self.shared
        for callee, first, second in self.pairs:
            if {(callee, first), (callee, second)} & self.written:
                kept |= {(callee, first), (callee, second)}
        for place, other, pair in self.disturbed:
            if (other is None or other in self.written) and (
                pair is None or pair in self.pairs
            ):
                kept.add(place)
        self._spread(kept, self.passed)
        return kept


def pass_unwritten_references_by_value(program, target) -> int:
    """Take ``inout`` from the parameters that are only read; returns how many parameters changed."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    references = _References(program)
    if not references.candidates:
        return 0
    references.read()
    changed = references.candidates - references.kept()
    for key, position in changed:
        for function in references.groups[key].functions:
            parameter = function.parameters[position]
            parameter.qualifiers = [
                qualifier
                for qualifier in parameter.qualifiers
                if str(qualifier).lower() != "inout"
            ]
    return len(changed)
