"""Local arrays of one structure that CUDA and HIP programs read and write as another structure.

The tiles of a matrix product are structures of packed numbers, ``struct Tile { int x[2]; };``, and a program loads two of
them at once through a structure of twice the size: ``load(((Wide*)tiles)[i], rows);``. Local variables have no address
in most targets, but both structures hold one array of the same type here. So the element ``j`` of ``((Wide*)tiles)[i]``
is the element ``i * 4 + j`` of all tiles::

    ((Wide*)tiles)[i].x[j]          ->  tiles[(i * 4 + j) / 2].x[(i * 4 + j) % 2]
    load(((Wide*)tiles)[i], rows);  ->  { Wide view; <copy in> load(view, rows); <copy out> }

The copies stand for the reference only while the call does not reach the tiles in another way. The program makes that
sure where no other argument names them. Any other view stays as it is, and is refused later.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
)
from .array_extents import fold_integer_constant
from .keyword_renames import source_identifier_names, unused_identifier_name
from .record_sizes import Layouts
from .record_types import parameter_type, walk

__all__ = ["read_record_views"]

_POINTER = re.compile(r"\s*(?P<record>[\w:]+)\s*\*\s*")
_ARRAY = re.compile(
    r"\s*(?:const\s+)?(?P<record>[\w:]+)\s*(?P<extents>(?:\[[^\[\]]*\]\s*)*)"
)
_WORD = re.compile(r"[A-Za-z_]\w*")
_SHARED = frozenset({"__shared__", "__device__", "__constant__", "static"})
# The fields that hold one statement or a list of them.
_BODIES = frozenset({"body", "if_body", "else_body"})
_MAX_WORDS = 256


def read_record_views(program):
    """Write the views of local arrays of structures in the functions of ``program`` as their elements."""
    functions, seen = [], set()
    for field in ("functions", "kernels", "statements"):
        for item in getattr(program, field, None) or []:
            if isinstance(item, FunctionNode) and id(item) not in seen:
                seen.add(id(item))
                functions.append(item)
    casts = [
        (function, [node for node in walk(function.body) if _is_view(node)])
        for function in functions
    ]
    if any(nodes for _, nodes in casts):
        views = _Views(program, functions)
        for function, nodes in casts:
            if nodes:
                views.run(function)


def _is_view(node):
    return (
        isinstance(node, ArrayAccessNode)
        and isinstance(node.array, CastNode)
        and _POINTER.fullmatch(str(node.array.target_type)) is not None
    )


def _lists(values):
    """The lists in ``values``, also those in the pairs that ``if`` chains keep."""
    for value in values:
        if isinstance(value, list):
            yield value
        if isinstance(value, (list, tuple)):
            yield from _lists([item for item in value if isinstance(item, tuple)])


def _is_repeatable(node):
    """Whether reading ``node`` twice gives one value and changes nothing."""
    return not any(
        isinstance(item, (FunctionCallNode, AssignmentNode))
        or str(getattr(item, "op", "")) in ("++", "--")
        for item in ([] if isinstance(node, str) else walk(node))
    )


def _names(node):
    names = set(_WORD.findall(node)) if isinstance(node, str) else set()
    for item in [] if isinstance(node, str) else walk(node):
        for value in vars(item).values():
            if isinstance(value, str):
                names.update(_WORD.findall(value))
    return names


class _Views:
    def __init__(self, program, functions):
        self.layouts = Layouts(program)
        self.functions = {}
        for function in functions:
            self.functions.setdefault(str(function.name), []).append(function)
        self.used = set(source_identifier_names(program))
        self.locals = {}

    def run(self, function):
        self.locals = {}
        for node in walk(function.body):
            if isinstance(node, VariableNode):
                shared = _SHARED & {str(word) for word in node.qualifiers or []}
                vtype = None if shared else str(node.vtype)
                if self.locals.setdefault(node.name, vtype) != vtype:
                    self.locals[node.name] = None
        self.elements(function)
        for node in [function, *walk(function.body)]:
            for field in _BODIES & vars(node).keys():
                if isinstance(getattr(node, field), FunctionCallNode):
                    setattr(node, field, [getattr(node, field)])
            for statements in _lists([*vars(node).values()]):
                self.calls(statements)

    # What a view stands for --------------------------------------------------------------------------------------
    def words(self, record):
        """The array ``(member, type, count)`` that is all that the structure ``record`` holds, or ``None``."""
        struct = self.layouts.records.get(record)
        if struct is None:
            return None
        members = [
            member
            for member in struct.members or []
            if not isinstance(member, (FunctionNode, StructNode))
            and "static" not in (getattr(member, "qualifiers", None) or [])
        ]
        size = self.layouts.layout(record)
        if len(members) != 1 or size is None:
            return None
        match = _ARRAY.fullmatch(str(getattr(members[0], "vtype", "")))
        element = match and self.layouts.layout(match["record"])
        if not element or match["extents"].count("[") != 1:
            return None
        count = size[0] // element[0]
        if count > _MAX_WORDS or match["record"] in self.layouts.records:
            return None
        return members[0].name, match["record"], count

    def view(self, node):
        """``(array, words of its elements, words of the view)`` of the view ``node``, or ``None``."""
        wide = _POINTER.fullmatch(str(node.array.target_type))["record"]
        array = node.array.expression
        root, depth = array, 0
        while isinstance(root, ArrayAccessNode):
            root, depth = root.array, depth + 1
        vtype = self.locals.get(root) if isinstance(root, str) else None
        match = _ARRAY.fullmatch(vtype or "")
        if match is None or match["extents"].count("[") != depth + 1:
            return None
        if not _is_repeatable(array) or not _is_repeatable(node.index):
            return None
        narrow, wide_words = self.words(match["record"]), self.words(wide)
        if narrow is None or wide_words is None or narrow[1] != wide_words[1]:
            return None
        return array, narrow, wide_words

    def word(self, view, index, position):
        """The word ``position`` of element ``index`` of ``view``."""
        array, (member, _, count), (_, _, wide) = view
        at = BinaryOpNode(
            BinaryOpNode(copy.deepcopy(index), "*", str(wide)), "+", position
        )
        known = fold_integer_constant(at, self.layouts.constants)
        if known is not None:
            tile, rest = (str(part) for part in divmod(known[0], count))
        else:
            tile = BinaryOpNode(at, "/", str(count))
            rest = BinaryOpNode(copy.deepcopy(at), "%", str(count))
        element = ArrayAccessNode(copy.deepcopy(array), tile)
        return ArrayAccessNode(MemberAccessNode(element, member), rest)

    # Elements -----------------------------------------------------------------------------------------------------
    def elements(self, function):
        """Write each ``((Wide*)tiles)[i].x[j]`` as the element of ``tiles`` that it is."""
        for node in walk(function.body):
            if (
                isinstance(node, ArrayAccessNode)
                and isinstance(node.array, MemberAccessNode)
                and _is_view(node.array.object)
                and _is_repeatable(node.index)
            ):
                view = self.view(node.array.object)
                if view is None or str(node.array.member) != view[2][0]:
                    continue
                found = self.word(view, node.array.object.index, node.index)
                node.array, node.index = found.array, found.index

    # Calls --------------------------------------------------------------------------------------------------------
    def calls(self, statements):
        for index, node in enumerate(statements):
            if not isinstance(node, FunctionCallNode):
                continue
            for position, argument in enumerate(node.args or []):
                if _is_view(argument):
                    written = self.is_written(node, position)
                    view = None if written is None else self.view(argument)
                    if view is None or self.is_reached_again(node, position, view):
                        continue
                    statements[index] = self.copied(node, position, view, written)
                    break

    def is_written(self, call, position):
        """Whether ``call`` may write its argument ``position``. ``None``: nobody knows."""
        candidates = [
            function
            for function in self.functions.get(str(call.name), ())
            if len(function.params or []) >= len(call.args)
        ]
        if not candidates:
            return None
        types = [
            parameter_type(function.params[position]).strip() for function in candidates
        ]
        if any("*" in vtype or "[" in vtype for vtype in types):
            return None
        return any("&" in vtype and "const" not in vtype.split() for vtype in types)

    def is_reached_again(self, call, position, view):
        root = view[0]
        while isinstance(root, ArrayAccessNode):
            root = root.array
        return any(
            root in _names(other)
            for index, other in enumerate(call.args)
            if index != position
        )

    def fresh(self, name):
        if name in self.used:
            name = unused_identifier_name(name, self.used)
        self.used.add(name)
        return name

    def copied(self, call, position, view, written):
        """The block that makes ``call`` with a copy of ``view``, and writes the copy back if it is ``written``."""
        _, _, (member, _, count) = view
        argument = call.args[position]
        record = _POINTER.fullmatch(str(argument.array.target_type))["record"]
        name, at, step = (self.fresh(f"cgl_view{part}") for part in ("", "_at", "_i"))

        def each(turn):
            own = ArrayAccessNode(MemberAccessNode(name, member), step)
            other = self.word(view, at, step)
            pair = (own, other) if turn == "in" else (other, own)
            return ForNode(
                VariableNode("int", step, "0"),
                BinaryOpNode(step, "<", str(count)),
                UnaryOpNode("++", step),
                [AssignmentNode(*pair)],
            )

        place = VariableNode("const int", at, argument.index)
        call.args[position] = name
        body = [place, VariableNode(record, name), each("in"), call]
        return BlockNode([*body, each("out")] if written else body)
