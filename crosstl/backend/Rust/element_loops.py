"""Rust ``for`` loops over the elements of an array or a slice, imported as loops over an index.

``for x in values.iter().rev()`` visits elements, which CrossGL has no statement for. The importer reads the iterator
as a sequence: a number of items, and the item at an index. The adapters ``rev``, ``skip``, ``take``, ``step_by``,
``enumerate`` and ``zip`` only change those two (core::iter::Iterator), so they need no storage. The loop variable is
a local that copies the element, or, for ``iter_mut`` and ``&mut values``, a name for the element itself, so that a
write through it reaches the array. Any other adapter is refused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable

from ..common_ast import ArrayAccessNode, MemberAccessNode
from .RustAst import (
    ArrayNode,
    AssignmentNode,
    FunctionCallNode,
    MatchStructPatternNode,
    RangeNode,
    ReferenceNode,
    TupleNode,
)
from .value_types import STRUCTURED_BUFFER_ELEMENT_RE, walk_nodes

_SOURCES = frozenset({"iter", "iter_mut", "into_iter"})
_TRANSPARENT = frozenset({"copied", "cloned", "by_ref", "into_iter"})
_COUNTED = frozenset({"skip", "take", "step_by"})
_ADAPTERS = _SOURCES | _TRANSPARENT | _COUNTED | {"rev", "enumerate", "zip"}
_DIMENSION = re.compile(r"\[([^\[\]]*)\]")
_INTEGER = re.compile(r"\d+")


@dataclass(frozen=True)
class _Item:
    """One item: ``text`` of the type ``type_name``, or the tuple of ``elements``."""

    text: str = ""
    type_name: str | None = None
    is_place: bool = False
    elements: tuple = ()


@dataclass(frozen=True)
class _Sequence:
    """The items of an iterator: their number, and the item at the index with a given spelling."""

    length: str
    item: Callable[[str], _Item]
    is_enumerated: bool = False


def _difference(left, right):
    if right == "0":
        return left
    if _INTEGER.fullmatch(left) and _INTEGER.fullmatch(right):
        return str(max(int(left) - int(right), 0))
    return f"({left} - {right})"


def _sum(left, right):
    if left == "0":
        return right
    return left if right == "0" else f"({left} + {right})"


def _smaller(left, right):
    if left == right:
        return left
    if _INTEGER.fullmatch(left) and _INTEGER.fullmatch(right):
        return str(min(int(left), int(right)))
    return f"min({left}, {right})"


class RustElementLoopMixin:
    """Members of ``RustToCrossGLConverter`` for loops over the elements of arrays and slices."""

    def generate_element_loop(self, node, indent, loop_contexts, nested_contexts):
        """The loop for ``for pattern in iterator``, or ``None`` when ``node`` does not visit elements."""
        if not self._visits_elements(node.iterable):
            return None
        setup = []
        sequence = self._element_sequence(
            node.iterable, node.body, setup, indent, loop_contexts
        )
        if sequence is None:
            return "".join(setup)

        indent_str = "    " * indent
        self.push_name_alias_scope()
        self.push_value_type_scope()
        try:
            pattern = node.pattern
            index = None
            if (
                sequence.is_enumerated
                and isinstance(pattern, TupleNode)
                and len(pattern.elements) == 2
                and isinstance(pattern.elements[0], str)
            ):
                # The count that ``enumerate`` gives is the index of the loop.
                index = self.declare_local_alias(
                    self.generate_enumerate_index_name(pattern.elements[0])
                )
                pattern = TupleNode(["_", pattern.elements[1]])
            else:
                index = self.next_for_loop_index_name()
            code = "".join(setup)
            code += (
                f"{indent_str}for (int {index} = 0; {index} < {sequence.length}; {index}++) "
                "{\n"
            )
            code += self._bind_item(pattern, sequence.item(index), indent + 1)
            code += self.generate_scoped_function_body(
                node.body, indent + 1, nested_contexts
            )
            return f"{code}{indent_str}}}\n"
        finally:
            self.pop_value_type_scope()
            self.pop_name_alias_scope()

    # Reading the iterator ---------------------------------------------------------------------------------------

    def _iterator_method(self, node):
        """The name of the method that the call ``node`` applies to an object, or ``None``."""
        if isinstance(node, FunctionCallNode) and isinstance(
            node.name, MemberAccessNode
        ):
            return node.name.member
        return None

    def _visits_elements(self, iterable):
        """Whether ``iterable`` is an iterator over an array or a slice, or such a value itself."""
        node = iterable
        while self._iterator_method(node) is not None:
            if self._iterator_method(node) in _SOURCES or (
                self._iterator_method(node) in {"enumerate", "zip"}
                and isinstance(node.name.object, RangeNode)
            ):
                return True
            node = node.name.object
        while isinstance(node, ReferenceNode):
            node = node.expression
        return self.array_element_type(self.infer_value_type(node)) is not None

    def _element_sequence(self, node, body, setup, indent, loop_contexts):
        """The sequence of the iterator ``node``, with the locals it needs added to ``setup``; ``None`` if refused."""
        method = self._iterator_method(node)
        if method is not None and (
            method in _ADAPTERS or self._visits_elements(node.name.object)
        ):
            if method not in _ADAPTERS:
                return self.refuse_import(
                    f"a 'for' loop over the iterator adapter '{method}' has no CrossGL loop",
                    placeholder=None,
                )
            source = node.name.object
            if method in _SOURCES and self._iterator_method(source) not in _ADAPTERS:
                return self._array_sequence(
                    source, method == "iter_mut", None, setup, indent, loop_contexts
                )
            sequence = self._element_sequence(
                source, body, setup, indent, loop_contexts
            )
            if sequence is None or method in _TRANSPARENT or method in _SOURCES:
                return sequence
            return self._adapted_sequence(
                method, sequence, node.args, body, setup, indent, loop_contexts
            )
        if isinstance(node, RangeNode):
            return self._range_sequence(node, setup, indent, loop_contexts)
        if isinstance(node, ReferenceNode):
            return self._array_sequence(
                node.expression, node.is_mutable, None, setup, indent, loop_contexts
            )
        return self._array_sequence(node, False, body, setup, indent, loop_contexts)

    def _adapted_sequence(
        self, method, sequence, args, body, setup, indent, loop_contexts
    ):
        length, item = sequence.length, sequence.item
        if method == "rev":
            last = _difference(self._count(length, setup, indent), "1")
            return _Sequence(length, lambda index: item(f"({last} - {index})"))
        if method == "enumerate":
            return _Sequence(
                length,
                lambda index: _Item(
                    elements=(_Item(f"uint({index})", "usize"), item(index))
                ),
                is_enumerated=True,
            )
        if len(args) != 1:
            return self.refuse_import(
                f"the iterator adapter '{method}' takes one argument", placeholder=None
            )
        if method == "zip":
            other = self._element_sequence(args[0], body, setup, indent, loop_contexts)
            if other is None:
                return None
            return _Sequence(
                self._count(_smaller(length, other.length), setup, indent),
                lambda index: _Item(elements=(item(index), other.item(index))),
            )
        amount = self._amount(args[0], setup, indent, loop_contexts)
        if method == "take":
            count = self._count(_smaller(length, amount), setup, indent)
            return replace(sequence, length=count)
        if method == "skip":
            count = self._count(_difference(length, amount), setup, indent)
            return _Sequence(count, lambda index: item(_sum(index, amount)))
        if _INTEGER.fullmatch(length) and _INTEGER.fullmatch(amount) and int(amount):
            count = str(-(-int(length) // int(amount)))
        else:
            count = self._count(
                f"(({length} + {amount} - 1) / {amount})", setup, indent
            )
        return _Sequence(count, lambda index: item(f"({index} * {amount})"))

    @staticmethod
    def length_text(value, type_name):
        """The number of elements of the array, slice or buffer ``value`` as an ``int``."""
        if STRUCTURED_BUFFER_ELEMENT_RE.match(str(type_name or "").strip()):
            return f"int(buffer_dimensions({value}))"
        return f"{value}.length()"

    def _array_sequence(self, node, is_mutable, body, setup, indent, loop_contexts):
        """The elements of the array or slice ``node``; ``body`` is given where the loop owns a copy of them."""
        while isinstance(node, ReferenceNode):
            is_mutable = is_mutable or node.is_mutable
            node = node.expression
        type_name = self.infer_value_type(node)
        element_type = self.array_element_type(type_name)
        size = self._static_length(type_name)
        if is_mutable:
            copies = []
            array = self._reference_place(node, indent, copies)
            if array is None:
                return self.refuse_import(
                    "a 'for' loop over mutable references to the elements of a value that is not a variable, "
                    "a field or an element",
                    placeholder=None,
                )
            setup += copies
        elif isinstance(node, ArrayNode) or (
            body is not None and size is not None and self._is_written(node, body)
        ):
            array = self.next_for_loop_iterable_name()
            declarator = self.result_declarator(type_name, array)
            setup.append(
                f"{'    ' * indent}{declarator} = {self.generate_expression(node)};\n"
            )
        else:
            code, array = self.generate_for_loop_iterable_expression(
                node, indent, loop_contexts
            )
            setup.append(code)
        return _Sequence(
            size or self.length_text(array, type_name),
            lambda index: _Item(f"{array}[{index}]", element_type, is_mutable),
        )

    def _static_length(self, type_name):
        """The size of the array type ``type_name``, or ``None`` for a slice or a buffer."""
        if not type_name:
            return None
        array = self.split_array_type(self.map_type(type_name))
        if array is None:
            return None
        return _DIMENSION.findall(array[1])[0].strip() or None

    def _is_written(self, node, body):
        """Whether ``body`` assigns to the variable that holds the array ``node``."""

        def variable(place):
            while isinstance(place, (MemberAccessNode, ArrayAccessNode)):
                place = (
                    place.object if isinstance(place, MemberAccessNode) else place.array
                )
            return place if isinstance(place, str) else None

        name = variable(node)
        return any(
            (isinstance(child, AssignmentNode) and variable(child.left) == name)
            or (
                isinstance(child, ReferenceNode)
                and child.is_mutable
                and variable(child.expression) == name
            )
            for child, _ in walk_nodes(body)
        )

    def _range_sequence(self, node, setup, indent, loop_contexts):
        """The integers of the range ``node``, for an adapter that pairs them with other items."""
        start = self._amount(node.start or "0", setup, indent, loop_contexts)
        if node.end is None:
            # The other side of a ``zip`` ends the loop.
            length = "2147483647"
        else:
            end = self._amount(node.end, setup, indent, loop_contexts)
            if node.inclusive:
                end = str(int(end) + 1) if _INTEGER.fullmatch(end) else f"({end} + 1)"
            length = self._count(_difference(end, start), setup, indent)
        bounds = [bound for bound in (node.start, node.end) if bound is not None]
        typed = [bound for bound in bounds if not self.is_typed_by_literals(bound)]
        types = [self.infer_value_type(bound) for bound in typed] + ["i32"]
        item_type = next(type_name for type_name in types if type_name)
        cast = self.map_type(item_type)

        def item(index):
            value = _sum(start, index)
            return _Item(value if cast == "int" else f"{cast}({value})", item_type)

        return _Sequence(length, item)

    def _amount(self, node, setup, indent, loop_contexts):
        """``node`` as an ``int`` that is evaluated once, before the loop."""
        code, value = self.generate_try_expression(node, indent, loop_contexts)
        setup.append(code)
        if _INTEGER.fullmatch(value.removesuffix("u")):
            return value.removesuffix("u")
        name = self.next_for_loop_bound_name()
        setup.append(f"{'    ' * indent}int {name} = int({value});\n")
        return name

    def _count(self, value, setup, indent):
        """``value`` as an ``int`` that can be repeated."""
        if re.fullmatch(r"\w+", value):
            return value
        name = self.next_for_loop_bound_name()
        setup.append(f"{'    ' * indent}int {name} = int({value});\n")
        return name

    # Binding the items ------------------------------------------------------------------------------------------

    def _item_type(self, item):
        if not item.elements:
            return item.type_name
        types = [self._item_type(element) for element in item.elements]
        return f"({', '.join(types)},)" if all(types) else None

    def _item_value(self, item):
        if not item.elements:
            return item.text
        name = self.map_type(self._item_type(item) or "")
        if name not in self.tuple_structs:
            return self.refuse_import(
                "a 'for' loop over tuples whose element types the importer cannot tell",
                placeholder="0",
            )
        return f"{name}({', '.join(self._item_value(part) for part in item.elements)})"

    def _bind_item(self, pattern, item, indent):
        """The locals that ``pattern`` binds to the parts of ``item``."""
        if self.is_discard_pattern(pattern):
            return ""
        if isinstance(pattern, ReferenceNode):
            return self._bind_item(
                pattern.expression, replace(item, is_place=False), indent
            )
        if isinstance(pattern, TupleNode):
            elements = item.elements or tuple(
                _Item(
                    f"{item.text}.{self.tuple_field_member_name(index)}",
                    element_type,
                    item.is_place,
                )
                for index, element_type in enumerate(
                    self.tuple_type_elements(item.type_name) or []
                )
            )
            if len(elements) == len(pattern.elements):
                return "".join(
                    self._bind_item(part, element, indent)
                    for part, element in zip(pattern.elements, elements)
                )
            if all(self.is_discard_pattern(part) for part in pattern.elements):
                return ""
            return self.refuse_import(
                "a 'for' loop pattern that destructures a value whose type the importer cannot tell"
            )
        if isinstance(pattern, MatchStructPatternNode) and not (
            item.elements or item.is_place
        ):
            return self.generate_match_pattern_bindings(item.text, pattern, indent)
        if not isinstance(pattern, str):
            return self.refuse_import(
                "a 'for' loop pattern other than a name, a reference, a tuple or a structure"
            )
        item_type = self._item_type(item)
        if item.is_place:
            self.current_name_alias_scope()[pattern] = item.text
            if item_type:
                self.add_value_type(pattern, item_type)
            return ""
        value = self._item_value(item)
        name = self.declare_local_alias(pattern)
        if item_type:
            self.add_value_type(pattern, item_type)
            self.add_value_type(name, item_type)
        return (
            f"{'    ' * indent}{self.result_declarator(item_type, name)} = {value};\n"
        )
