"""References to arrays in a buffer, as pointers to their elements.

``constant float3 (&points)[4] [[buffer(0)]]`` names the buffer that ``constant float3* points`` names, and its
elements lie the same bytes apart (MSL 3.2 sections 2.2 and 5.2). CrossGL kept the parameter as an array, whose
elements the other targets place by their own rules: ``float3`` 12 bytes apart in HLSL, ``packed_float3`` 16 bytes in
GLSL, and the ``uchar`` elements of Metal output became ``int``.

:func:`point_reference_arrays` makes a pointer of such a parameter, so that it gets the element layout of a buffer, and
of each reference that it initializes: a local ``constant float3 (&p)[4] = points;`` or the parameter of a function
that it is passed to. The extent then goes into the program: ``sizeof(points)`` and ``points.size()`` become numbers,
and ``for (auto p : points)`` counts to it. ``array<float3, 4> copy = points;`` copies the elements one by one.

A reference used in any other way, or a function's reference that also takes an array that is in no buffer, stays an
array. So does one to elements that have no known layout, such as textures.
"""

from __future__ import annotations

from typing import Any, Iterator

from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    InitializerListNode,
    MethodCallNode,
    RangeForNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["point_reference_arrays"]

_ENTRIES = frozenset({"vertex", "fragment", "kernel", "mesh", "object"})
_BUFFER_SPACES = frozenset({"constant", "device"})
_SKIPPED = frozenset({"parent", "source_location"})
_MOST_COPIED = 64
_NAME_FIELDS = frozenset({"name", "member", "method", "vtype"})


class _Reference:
    """A reference to an array: its declaration, the type of an element and the number of elements."""

    def __init__(self, declaration, element, extent, position=None):
        self.declaration = declaration
        self.element = element
        self.extent = extent
        self.position = position  # the index of a parameter
        self.uses = []

    def point(self):
        declaration = self.declaration
        declaration.vtype = f"{self.element}*"
        declaration.array_sizes = []
        for suffix in ("declarator_type_suffix", "declarator_type_suffix_grouped"):
            if hasattr(declaration, suffix):
                setattr(declaration, suffix, type(getattr(declaration, suffix))())


def _slots(node: Any) -> Iterator[tuple[Any, Any, Any]]:
    """``(container, key, child)`` of each child of a node, list or dictionary."""
    if isinstance(node, (list, tuple)):
        for index, child in enumerate(node):
            yield node, index, child
    elif isinstance(node, dict):
        for key, child in node.items():
            yield node, key, child
    elif hasattr(node, "__dict__") and not isinstance(node, type):
        for field, child in list(vars(node).items()):
            if field not in _SKIPPED:
                yield node, field, child


def _put(container, key, value):
    if isinstance(container, (list, dict)):
        container[key] = value
    else:
        setattr(container, key, value)


def _name(node: Any) -> str | None:
    """The variable an operand names, which the parser leaves as text in some places."""
    if isinstance(node, str):
        return node
    if isinstance(node, VariableNode) and not node.vtype:
        return node.name
    return None


class _Scope:
    """The references to arrays that a function declares, with their uses, and the calls in it."""

    def __init__(self, function, converter):
        self.function = function
        self.converter = converter
        self.references: dict[str, _Reference] = {}
        self.initializers: dict[str, Any] = {}
        self.calls: list[FunctionCallNode] = []
        self.names: set[str] = set()
        self.pointed: set[str] = set()
        parameters = list(getattr(function, "params", None) or [])
        body = getattr(function, "body", None)
        for position, parameter in enumerate(parameters):
            self._declare(parameter, position)
        self._declare_locals(body, set())
        self._collect(body, None, set())

    def _declare(self, declaration, position=None):
        name = getattr(declaration, "name", None)
        if name in self.names:
            # A second declaration of a name hides the first in its block, so the uses are not told apart.
            self.pointed.discard(name)
            return
        self.names.add(name)
        reference = _reference(self.converter, declaration, position)
        if reference is not None:
            self.references[name] = reference
            self.pointed.add(name)

    def _declare_locals(self, node, seen):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, RangeForNode) or (
            isinstance(node, VariableNode) and node.vtype
        ):
            self._declare(node)
        for _container, _key, child in _slots(node):
            self._declare_locals(child, seen)

    def _collect(self, node, owner, seen):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, FunctionCallNode):
            self.calls.append(node)
        elif isinstance(node, AssignmentNode) and isinstance(node.left, VariableNode):
            if node.left.vtype and node.left.name in self.references:
                self.initializers[node.left.name] = node.right
        if not isinstance(node, (list, tuple, dict)):
            owner = node
        for container, key, child in _slots(node):
            name = _name(child)
            if name in self.references and key not in _NAME_FIELDS:
                self.references[name].uses.append((owner, container, key))
            self._collect(child, owner, seen)


def _reference(converter, declaration, position):
    """The :class:`_Reference` of a declaration, or ``None`` when it is no reference to an array in a buffer."""
    if not isinstance(declaration, VariableNode):
        return None
    text = str(declaration.vtype or "").strip()
    qualifiers = set(converter.effective_declaration_qualifiers(declaration))
    if not text.endswith("&") or not qualifiers & _BUFFER_SPACES:
        return None
    element = text[:-1].strip()
    sizes = list(declaration.array_sizes or [])
    if not sizes:
        parts = converter.metal_array_type_parts(converter.resolve_type_alias(element))
        if parts is None:
            return None
        element, sizes = parts[0], [parts[1]]
    for size in reversed(sizes[1:]):
        extent = converter.evaluate_concrete_array_extent(
            size if isinstance(size, str) else converter.format_array_extent(size)
        )
        if not isinstance(extent, int):
            return None
        element = f"array<{element}, {extent}>"
    if sizes[0] is None or not converter.metal_type_has_layout(element):
        return None
    return _Reference(declaration, element, sizes[0], position)


class _Program:
    """Which references of a program's functions can be pointers."""

    def __init__(self, functions, converter):
        self.scopes = [
            _Scope(function, converter)
            for function in functions
            if not getattr(function, "template_parameters", None)
        ]
        self.named: dict[str, list[_Scope]] = {}
        for scope in self.scopes:
            self.named.setdefault(str(scope.function.name), []).append(scope)
        self.templates = {
            str(function.name)
            for function in functions
            if getattr(function, "template_parameters", None)
        }

    def settle(self):
        """Keep each reference an array that cannot be a pointer, and so each one bound to it."""
        settled = False
        while not settled:
            settled = True
            for scope in self.scopes:
                for name in sorted(scope.pointed):
                    if not self._can_point(scope, scope.references[name]):
                        scope.pointed.discard(name)
                        settled = False

    def _can_point(self, scope, reference):
        return self._is_bound_to_pointer(scope, reference) and all(
            self._takes_pointer(scope, reference, *use) for use in reference.uses
        )

    def _is_bound_to_pointer(self, scope, reference):
        position = reference.position
        if position is None:
            name = _name(scope.initializers.get(reference.declaration.name))
            return name in scope.pointed
        if _is_entry(scope.function):
            return True
        overloads = self.named[str(scope.function.name)]
        if any(
            _parameter_text(other, position) != _parameter_text(scope, position)
            for other in overloads
            if len(other.function.params) > position
        ):
            # The extents may be all that tells the functions apart.
            return False
        arguments = [
            (caller, call.args[position])
            for caller in self.scopes
            for call in caller.calls
            if _name(call.name) == scope.function.name and len(call.args) > position
        ]
        return bool(arguments) and all(
            _name(argument) in caller.pointed for caller, argument in arguments
        )

    def _takes_pointer(self, scope, reference, owner, container, key):
        """Whether the place of a use takes a pointer to the first element as it takes the array."""
        if isinstance(owner, ArrayAccessNode):
            return key == "array"
        if isinstance(owner, UnaryOpNode):
            return owner.op == "*"
        if isinstance(owner, BinaryOpNode):
            return owner.op in ("+", "-")
        if isinstance(owner, CastNode):
            return str(owner.target_type).rstrip().endswith("*")
        if isinstance(owner, RangeForNode):
            return key == "iterable"
        if isinstance(owner, MethodCallNode):
            return key == "object" and owner.method == "size" and not owner.args
        if isinstance(owner, AssignmentNode):
            return key == "right" and (
                self._is_pointer(scope, owner.left) or _is_copy(scope, reference, owner)
            )
        if isinstance(owner, FunctionCallNode) and container is owner.args:
            return _name(owner.name) == "sizeof" or self._passes_pointer(owner, key)
        return False

    @staticmethod
    def _is_pointer(scope, target):
        if not isinstance(target, VariableNode):
            return False
        if target.name in scope.references:
            return target.name in scope.pointed
        kind = str(target.vtype or "").strip()
        return not kind or kind == "auto" or kind.endswith("*")

    def _passes_pointer(self, call, position):
        name = str(_name(call.name))
        callees = self.named.get(name, [])
        if name in self.templates or not callees:
            return False
        for callee in callees:
            if len(callee.function.params) <= position:
                return False
            parameter = callee.function.params[position]
            if parameter.name not in callee.pointed and not str(
                parameter.vtype
            ).rstrip().endswith("*"):
                return False
        return True


def _is_copy(scope, reference, assignment):
    """Whether an assignment declares a ``metal::array`` as a copy of a reference to a few elements."""
    target = assignment.left
    if not isinstance(target, VariableNode) or not target.vtype:
        return False
    declared = scope.converter.resolve_type_alias(target.vtype)
    return (
        not target.array_sizes
        and str(declared).rstrip().endswith(">")
        and scope.converter.metal_array_type_parts(declared) is not None
        and 0 < _count(scope, reference) <= _MOST_COPIED
    )


def _count(scope, reference):
    extent = reference.extent
    if not isinstance(extent, str):
        extent = scope.converter.format_array_extent(extent)
    count = scope.converter.evaluate_concrete_array_extent(extent)
    return count if isinstance(count, int) else 0


def _is_entry(function):
    return str(getattr(function, "qualifier", None) or "") in _ENTRIES


def _parameter_text(scope, position):
    parameter = scope.function.params[position]
    return parameter.vtype, [str(size) for size in parameter.array_sizes or []]


def _count_loop(scope, reference, loop):
    """``for (T v : points)`` as a loop that counts to the number of elements."""
    index = f"{loop.name}_index"
    while index in scope.names:
        index += "_"
    scope.names.add(index)
    kind = str(loop.vtype).strip()
    base = kind.rstrip("&").strip()
    qualifiers = list(loop.qualifiers or [])
    if base == "auto":
        base = reference.element
    if kind.endswith("&"):
        base += "&"
        spaces = set(reference.declaration.qualifiers or []) & _BUFFER_SPACES
        qualifiers += sorted(spaces - set(qualifiers))
    value = VariableNode(base, loop.name, qualifiers=qualifiers)
    value.pointee_qualifiers = list(qualifiers)
    counter = VariableNode("", index)
    element = ArrayAccessNode(loop.iterable, counter)
    counted = ForNode(
        AssignmentNode(VariableNode("uint", index), "0"),
        BinaryOpNode(counter, "<", reference.extent),
        UnaryOpNode("++", counter),
        [AssignmentNode(value, element), *(loop.body or [])],
    )
    counted.loop_attribute = loop.loop_attribute
    counted.source_location = getattr(loop, "source_location", None)
    return counted


def _write_extents(scope, reference):
    """Write the number of elements where the program reads it from the type of the reference."""
    body = scope.function.body
    replaced = {}
    for owner, _container, _key in reference.uses:
        if isinstance(owner, RangeForNode):
            replaced[id(owner)] = _count_loop(scope, reference, owner)
        elif isinstance(owner, MethodCallNode):
            replaced[id(owner)] = reference.extent
        elif isinstance(owner, FunctionCallNode) and _name(owner.name) == "sizeof":
            size = FunctionCallNode("sizeof", [reference.element])
            replaced[id(owner)] = BinaryOpNode(reference.extent, "*", size)
        elif isinstance(owner, AssignmentNode) and _is_copy(scope, reference, owner):
            owner.right = InitializerListNode(
                [
                    ArrayAccessNode(VariableNode("", _name(owner.right)), str(index))
                    for index in range(_count(scope, reference))
                ]
            )
    if replaced:
        _replace(body, replaced, set())


def _replace(node, replaced, seen):
    if id(node) in seen:
        return
    seen.add(id(node))
    for container, key, child in _slots(node):
        if id(child) in replaced and not isinstance(container, tuple):
            child = replaced[id(child)]
            _put(container, key, child)
        _replace(child, replaced, seen)


def point_reference_arrays(converter: Any, functions: list[Any]) -> int:
    """Make pointers of the references to arrays in buffers; returns how many."""
    program = _Program(functions, converter)
    program.settle()
    changed = 0
    for scope in program.scopes:
        for name in sorted(scope.pointed):
            reference = scope.references[name]
            _write_extents(scope, reference)
            reference.point()
            changed += 1
    return changed
