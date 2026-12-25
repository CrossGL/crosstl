"""Slang's generic parameters that take any number of arguments, ``each T``, in the concrete copies of generics.

A copy knows how many arguments a pack has, so each ``expand`` is written out once for every one of them::

    int sum<each T>(expand each T terms)        int sum_int_float(int terms_0, float terms_1)
    {                                           {
        int s = 0;                                  int s = 0;
        expand s += int(each terms);                s += int(terms_0);
        return s;                                   s += int(terms_1);
    }                                               return s;
                                                }
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import (
    SKIPPED_FIELDS,
    ObjectProblem,
    generic_parameters_of,
    nodes_below,
    reference,
)
from .slang_type_names import (
    evaluated,
    split_arguments,
    split_generic,
    substitute,
    unify,
)
from .SlangAst import (
    ASTNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    PackNode,
    VariableNode,
)

__all__ = ["Packs", "concrete_type", "flat", "pack_call_values", "structure_values"]

_CALL = re.compile(r"(\w+)\((.*)\)", re.S)
_EACH = re.compile(r"\beach\s+(\w+\([^()]*(?:\([^()]*\)[^()]*)*\)|\w+)")
_FUNCTIONS = re.compile(r"\b(countof|__first|__last)\(")


def flat(values) -> tuple:
    """Generic arguments with those of the packs among them written out."""
    made = []
    for value in values:
        made.extend(value if isinstance(value, tuple) else [value])
    return tuple(made)


def concrete_type(text, values) -> str:
    """The type ``text`` of a generic declaration for the generic arguments ``values``."""
    packs = {name: value for name, value in values.items() if isinstance(value, tuple)}
    if packs:
        text = Packs(packs).text(str(text))
        values = {name: value for name, value in values.items() if name not in packs}
    return substitute(text, values)


def _numbers(texts):
    """The integers ``texts`` write, or ``None`` while one of them names a parameter."""
    values = [evaluated(str(text), lambda name: None) for text in texts]
    return None if None in values else [int(value) for value in values]


def _closing(text, start):
    """The index of the bracket that closes the one at ``start``, or -1."""
    opening = text[start]
    closing = {"<": ">", "(": ")"}[opening]
    depth = 0
    for index in range(start, len(text)):
        depth += {opening: 1, closing: -1}.get(text[index], 0)
        if depth == 0:
            return index
    return -1


class Packs:
    """The packs of one copy: ``values`` maps the name of each to its types or values."""

    def __init__(self, values):
        self.values = values
        self.words = re.compile(
            rf"\b(?:{'|'.join(map(re.escape, values)) or '(?!)'})\b"
        )
        self.parameters = {}
        self.members = []
        self.types = {}
        self.seen = {}

    # ------------------------------------------------------------ types

    def pack(self, text):
        """The elements of the pack ``text`` names or computes, or ``None``."""
        text = text.strip()
        if text in self.values:
            return self.values[text]
        call = _CALL.fullmatch(text)
        if call is None:
            return None
        name, arguments = call[1], split_arguments(call[2])
        if name == "__pack":
            return tuple(arguments)
        packs = [self.pack(item) for item in arguments]
        if not packs or packs[0] is None:
            return None
        made = list(packs[0])
        if name in ("__trimFirst", "__trimLast"):
            return tuple(made[1:] if name == "__trimFirst" else made[:-1])
        numbers = arguments[1:]
        other = packs[1] if name in ("__shapePermute", "__shapeConcat") else ()
        if other is None:
            return None
        if name == "__shapePermute":
            numbers = other
        elif name == "__shapeConcat":
            numbers = arguments[2:]
        numbers = _numbers(numbers)
        if numbers is None:
            return None
        if name == "__shapePermute":
            made = [made[item] for item in numbers]
        elif name == "__shapeReduce":
            made[numbers[0]] = "1"
        elif name == "__shapeSwap":
            left, right = numbers
            made[left], made[right] = made[right], made[left]
        elif name == "__shapeConcat":
            sizes = _numbers([made[numbers[0]], other[numbers[0]]])
            made[numbers[0]] = str(sum(sizes))
        else:
            return None
        return tuple(made)

    def length(self, text):
        """How many elements the packs behind each ``each`` in ``text`` have, or ``None`` without one."""
        found = {
            len(pack)
            for pack in (self.pack(item[1]) for item in _EACH.finditer(text))
            if pack is not None
        }
        if len(found) > 1:
            raise ObjectProblem(f"'expand {text}' over packs of different lengths")
        return found.pop() if found else None

    def element(self, text, index):
        def chosen(found):
            pack = self.pack(found[1])
            return found[0] if pack is None else pack[index]

        return _EACH.sub(chosen, text)

    def text(self, text):
        """The type or generic name ``text`` with its packs written out."""
        if not self.words.search(text):
            return text
        made, index = "", 0
        while index < len(text):
            end = _closing(text, index) if text[index] == "<" else -1
            if end < 0:
                made += text[index]
                index += 1
                continue
            made += f"<{', '.join(self.arguments(text[index + 1 : end]))}>"
            index = end + 1
        while found := _FUNCTIONS.search(made):
            end = _closing(made, found.end() - 1)
            pack = self.pack(made[found.end() : end])
            if pack is None:
                break
            made = made[: found.start()] + self.chosen(found[1], pack) + made[end + 1 :]
        return made

    def arguments(self, text):
        made = []
        for argument in split_arguments(text):
            if argument.startswith("expand "):
                pattern = argument[len("expand ") :]
                count = self.length(pattern)
                if count is None:
                    made.append(f"expand {self.text(pattern)}")
                    continue
                made.extend(
                    self.text(self.element(pattern, index)) for index in range(count)
                )
                continue
            pack = self.pack(argument)
            made.extend([self.partial(argument)] if pack is None else pack)
        return made

    def partial(self, argument):
        """``__shapePermute(D, Order)`` with the pack ``D`` of a structure written into it, before ``Order`` is known."""
        if not argument.startswith("__shape"):
            return self.text(argument)
        return self.words.sub(
            lambda found: f"__pack({', '.join(self.values[found[0]])})", argument
        )

    def chosen(self, function, pack):
        if function == "countof":
            return str(len(pack))
        if not pack:
            raise ObjectProblem(f"'{function}' of an empty pack")
        return pack[0 if function == "__first" else -1]

    # ------------------------------------------------------------ expressions

    def elements(self, node):
        """The expressions a pack expression stands for, or ``None`` when ``node`` is none."""
        if isinstance(node, (VariableNode, str)):
            name = node if isinstance(node, str) else node.name
            names = self.parameters.get(name)
            if names is not None:
                return [reference(item) for item in names]
            pack = self.pack(str(name))
            return None if pack is None else list(pack)
        if isinstance(node, FunctionCallNode) and node.args:
            if node.name in ("__trimFirst", "__trimLast"):
                items = self.elements(node.args[0])
                if items is not None:
                    return items[1:] if node.name == "__trimFirst" else items[:-1]
        return None

    def tuple_length(self, node):
        name = getattr(node, "name", None) if isinstance(node, VariableNode) else None
        base, arguments = split_generic(self.text(str(self.types.get(name) or "")))
        if base != "Tuple" or arguments is None:
            return None
        return len(arguments)

    def patterns(self, node):
        """The ``each`` nodes and the texts of ``node`` that belong to the ``expand`` around it."""
        if isinstance(node, PackNode):
            if node.kind == "each":
                yield node
                return
            return
        if isinstance(node, str):
            yield node
        elif isinstance(node, (list, tuple)):
            for item in node:
                yield from self.patterns(item)
        elif isinstance(node, ASTNode):
            for value in vars(node).values():
                yield from self.patterns(value)

    def expanded(self, node):
        found = set()
        for item in self.patterns(node.expression):
            if isinstance(item, str):
                length = self.length(item)
            else:
                elements = self.elements(item.expression)
                length = (
                    self.tuple_length(item.expression)
                    if elements is None
                    else len(elements)
                )
            if length is not None:
                found.add(length)
        if not found:
            # The pack belongs to a generic function in the structure this is a copy of.
            return [self.node(node)]
        if len(found) != 1:
            raise ObjectProblem("an 'expand' over packs of different lengths")
        return [
            self.node(self.each(copy.deepcopy(node.expression), index))
            for index in range(found.pop())
        ]

    def each(self, node, index):
        """``node`` with every ``each`` in it replaced by the element ``index``."""
        if isinstance(node, PackNode):
            if node.kind != "each":
                return node
            elements = self.elements(node.expression)
            if elements is None:
                return MemberAccessNode(node.expression, f"_{index}")
            return elements[index]
        if isinstance(node, str):
            return self.element(node, index)
        if isinstance(node, list):
            node[:] = [self.each(item, index) for item in node]
        elif isinstance(node, tuple):
            return tuple(self.each(item, index) for item in node)
        elif isinstance(node, ASTNode):
            for field, value in list(vars(node).items()):
                if isinstance(value, (ASTNode, str, list, tuple)):
                    setattr(node, field, self.each(value, index))
        return node

    def node(self, node):
        """``node`` with its packs written out; lists change in place."""
        if isinstance(node, str):
            return self.text(node)
        if isinstance(node, tuple):
            return tuple(self.node(item) for item in node)
        if isinstance(node, dict):
            return node
        if not isinstance(node, (list, ASTNode)):
            return node
        if id(node) in self.seen:
            return self.seen[id(node)][1]
        if isinstance(node, FunctionCallNode) and node.name in (
            "countof",
            "__first",
            "__last",
        ):
            elements = self.elements(node.args[0]) if node.args else None
            if elements is not None:
                return self.chosen(node.name, elements)
        self.seen[id(node)] = (node, node)
        if isinstance(node, list):
            made = []
            for item in node:
                if isinstance(item, PackNode) and item.kind == "expand":
                    made.extend(self.expanded(item))
                elif isinstance(item, VariableNode) and item.name in self.parameters:
                    made.extend(self.elements(item))
                else:
                    made.append(self.node(item))
            node[:] = made
            return node
        for field, value in list(vars(node).items()):
            if field == "copies" or (
                field in SKIPPED_FIELDS and not isinstance(value, ASTNode)
            ):
                continue
            setattr(node, field, self.node(value))
        return node

    # ------------------------------------------------------------ declarations

    def function(self, function):
        """Write out the packs of the function ``function``, a copy, in place."""
        names = {
            item.name
            for item in nodes_below([function.params, function.body])
            if isinstance(item, VariableNode)
        }
        self.types = {
            item.name: item.vtype
            for item in [
                *self.members,
                *nodes_below([function.params, function.body]),
            ]
            if isinstance(item, VariableNode) and item.vtype
        }
        self.parameters = {}
        made = []
        for parameter in function.params:
            pattern = pack_pattern(parameter, self.values)
            if pattern is None or self.length(pattern) is None:
                made.append(parameter)
                continue
            own = []
            for index in range(self.length(pattern)):
                name = f"{parameter.name}_{index}"
                while name in names:
                    name += "_"
                names.add(name)
                own.append(name)
                item = copy.deepcopy(parameter)
                item.name = name
                item.vtype = self.element(pattern, index)
                item.qualifiers = [
                    word
                    for word in parameter.qualifiers or []
                    if word not in ("expand", "each")
                ]
                made.append(item)
            self.parameters[parameter.name] = own
        function.params[:] = made
        self.node(function)

    def structure(self, struct):
        self.members = copy.deepcopy(struct.members)
        for method in struct.methods or []:
            if isinstance(method, FunctionNode):
                self.function(method)
        self.parameters = {}
        self.node(struct)


def pack_pattern(parameter, packs):
    """``Box<each T>`` for the parameter ``expand Box<each T> boxes``, or ``None`` for one that takes one value."""
    kind = str(parameter.vtype)
    if kind in packs:
        # ``each`` may be among the qualifiers.
        return f"each {kind}"
    if "expand" in (parameter.qualifiers or []) or kind.startswith("each "):
        return kind
    return None


def structure_values(importer, node, arguments):
    """The generic arguments of a structure one of whose parameters is a pack, or ``None`` for a wrong count."""
    parameters = generic_parameters_of(node)
    found = _explicit(importer, parameters, arguments)
    return found if len(found) == len(parameters) else None


def _explicit(importer, parameters, arguments):
    """The parameters the written generic arguments give; a pack takes those the ones after it leave."""
    # ``__shapeSwap(__pack(16, 32), 0, 1)`` has all its numbers by now.
    known = Packs({})
    arguments = [
        item for argument in arguments for item in known.pack(argument) or (argument,)
    ]
    found, position = {}, 0
    for index, parameter in enumerate(parameters):
        if parameter.variadic:
            after = sum(
                not item.variadic and item.default is None
                for item in parameters[index + 1 :]
            )
            end = max(position, len(arguments) - after)
            taken = arguments[position:end]
            found[parameter.name] = tuple(
                importer.constant_value(item) if parameter.is_value else item
                for item in taken
            )
            position = end
        elif position < len(arguments):
            item = arguments[position]
            found[parameter.name] = (
                importer.constant_value(item) if parameter.is_value else item
            )
            position += 1
    return found


def _match(pattern, actual, packs, names, found):
    """Match a parameter type that names packs inside its generic arguments, as ``Tuple<expand each T>`` does."""
    base, wanted = split_generic(pattern)
    other, values = split_generic(actual)
    if wanted is None or values is None or base != other:
        unify(pattern, actual, names, found)
        return
    if len(wanted) > len(values) + 1:
        return
    for index, item in enumerate(wanted):
        plain = re.sub(r"^expand\s+", "", item)
        name = re.sub(r"^each\s+", "", plain)
        if name in packs:
            end = len(values) - (len(wanted) - index - 1)
            found.setdefault(name, tuple(values[index:end]))
            return
        if plain != item:
            _match_elements(plain, values[index:], packs, found)
            return
        if index < len(values):
            unify(item, values[index], names, found)


def _match_elements(pattern, actuals, packs, found):
    """Find the packs in ``pattern``, such as ``Box<each T>``, from one type for each element."""
    own = [item[1] for item in _EACH.finditer(pattern) if item[1] in packs]
    plain = _EACH.sub(lambda item: item[1], pattern)
    elements = []
    for actual in actuals:
        single = {}
        if actual is not None:
            unify(plain, actual, own, single)
        elements.append(single)
    for name in own:
        if all(name in single for single in elements):
            found.setdefault(name, tuple(single[name] for single in elements))


def pack_call_values(importer, function, explicit, types):
    """The generic arguments of a call of a function with packs, or ``None`` when they do not fit it."""
    parameters = generic_parameters_of(function)
    packs = {item.name for item in parameters if item.variadic}
    names = [item.name for item in parameters if not item.variadic]
    found = {}
    if explicit is not None:
        found = _explicit(
            importer, parameters, [importer.resolved(item) for item in explicit]
        )
        # ``sum<3>(1, 2, 3)`` leaves the pack to the arguments.
        found = {name: value for name, value in found.items() if value != ()}
    patterns = [pack_pattern(item, packs) for item in function.params]
    spread = sum(pattern is not None for pattern in patterns)
    left = len(types) - (len(patterns) - spread)
    if left < 0 or (left % spread if spread else left):
        return None
    share = left // spread if spread else 0
    position = 0
    for parameter, pattern in zip(function.params, patterns):
        if pattern is not None:
            _match_elements(
                pattern,
                [
                    importer.generic_spelling(item, pattern)
                    for item in types[position : position + share]
                ],
                packs,
                found,
            )
            position += share
            continue
        actual = types[position]
        position += 1
        if actual is not None:
            wanted = importer.generic_member_type(parameter)
            _match(
                wanted, importer.generic_spelling(actual, wanted), packs, names, found
            )
    for constraint in getattr(function, "generic_constraints", None) or []:
        name = str(constraint.parameter)
        if getattr(constraint, "relation", None) == "==" and name in packs:
            kind = importer.resolved(str(constraint.constraint_type))
            found[name] = (kind,) * len(found.get(name, (kind,) * share))
    for parameter in parameters:
        if parameter.name not in found:
            if parameter.default is not None:
                found[parameter.name] = parameter.default
            elif parameter.variadic and not share:
                found[parameter.name] = ()
            else:
                return None
        if parameter.is_value and not parameter.variadic:
            found[parameter.name] = importer.constant_value(found[parameter.name])
    return {item.name: found[item.name] for item in parameters}
