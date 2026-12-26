"""Rust iterators that closures work on, ``v.iter().map(|x| x * k).sum::<f32>()``, as loops over their elements.

CrossGL has neither iterators nor closures. A call that uses up an iterator becomes a block with a ``for`` loop::

    { let mut total: f32 = 0.0; for x in v.iter() { total += x * k; } total }

``map``, ``filter``, ``filter_map`` and ``take_while`` become the first statements of the loop's body, also where the
source has a ``for`` loop over them. ``sum``, ``product``, ``fold``, ``count``, ``min``, ``max``, ``reduce``, ``any``,
``all``, ``find``, ``position`` and ``for_each`` visit the elements in order, and ``any``, ``all``, ``find`` and ``position`` stop at the first one that
decides them (core::iter::Iterator). What the loop itself visits is read by :mod:`.element_loops`.

An iterator that is kept in a variable, and a sum whose type only its use tells, stay as they are and are refused later.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import ArrayAccessNode, ASTNode, FunctionCallNode, MemberAccessNode
from .closure_calls import _body_with as closure_value
from .closure_calls import _names as used_names
from .closure_calls import _returns
from .closure_calls import _substituted as substituted
from .closure_calls import _written_names as written_names
from .closure_calls import bound_names, function_bodies, nodes_below
from .RustAst import (
    ArrayNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    ClosureNode,
    ClosureParameterNode,
    ForNode,
    IfNode,
    LetNode,
    LetPatternConditionNode,
    NonePath,
    RangeNode,
    ReferenceNode,
    ReturnNode,
    TryNode,
    TupleNode,
    UnaryOpNode,
)

__all__ = ["expand_iterator_calls"]

_SOURCES = frozenset({"iter", "iter_mut", "into_iter"})
_ADAPTERS = _SOURCES | {
    "copied",
    "cloned",
    "by_ref",
    "rev",
    "skip",
    "take",
    "step_by",
    "enumerate",
    "zip",
}
_STAGES = frozenset({"map", "filter", "filter_map", "take_while"})
_TRANSPARENT = frozenset({"copied", "cloned", "by_ref"})
_CONSUMERS = {
    "sum": 0,
    "product": 0,
    "count": 0,
    "fold": 2,
    "any": 1,
    "all": 1,
    "find": 1,
    "position": 1,
    "for_each": 1,
    "min": 0,
    "max": 0,
    "min_by": 1,
    "max_by": 1,
    "min_by_key": 1,
    "max_by_key": 1,
    "reduce": 1,
}
_COMPARISONS = frozenset({"cmp", "partial_cmp", "total_cmp"})
_FLOATS = frozenset({"f32", "f64"})
_INTEGERS = frozenset(
    f"{sign}{width}" for sign in "iu" for width in (8, 16, 32, 64, "size")
)
_ARRAY = re.compile(r"(?:&(?:mut )?)?[\w:<>, ]+?\[([^\[\]]*)\]")
_FROM_FUNCTION = frozenset(
    f"{path}array::from_fn" for path in ("", "core::", "std::")
) | {"from_fn"}
_VECTOR = re.compile(r"(?:\w+::)*(?:D|I|U|I16|U16|I64|U64)?Vec(?:[234]|3A)")


# The longest array literal whose ``map`` is written for each element.
_WRITTEN_OUT = 16


def expand_iterator_calls(program) -> None:
    """Write the iterator calls in the functions of ``program`` as loops."""
    for function in function_bodies(program):
        _Expansion(function).run()


def _method(node):
    """``(object, method, type argument, arguments)`` of a method call, else ``None``."""
    if not isinstance(node, FunctionCallNode) or not isinstance(
        node.name, MemberAccessNode
    ):
        return None
    member = str(node.name.member).replace("::<", "<")
    name, _bracket, argument = member.partition("<")
    return node.name.object, name, argument[:-1].strip() or None, node.args


def _array_length(type_name):
    """``"4"`` for ``&[f32; 4]``, which the parser writes ``&f32[4]``, ``""`` for a slice, and ``None`` otherwise."""
    match = _ARRAY.fullmatch(type_name.strip())
    return match[1].strip() if match else None


def _slice(node):
    """``a.iter().skip(i).take(n)`` for ``a[i..i + n].iter()``, which visits the same elements."""
    call = _method(node)
    if call is None or call[1] not in _SOURCES:
        return node
    part = _plain(call[0])
    if not isinstance(part, ArrayAccessNode) or not isinstance(part.index, RangeNode):
        return node
    first, last = part.index.start, part.index.end
    result = FunctionCallNode(MemberAccessNode(part.array, call[1]), [])
    if first is not None:
        result = FunctionCallNode(MemberAccessNode(result, "skip"), [first])
    if last is not None:
        count = last if first is None else BinaryOpNode(last, "-", first)
        if part.index.inclusive:
            count = BinaryOpNode(count, "+", "1")
        result = FunctionCallNode(MemberAccessNode(result, "take"), [count])
    return result


def _is_source(node):
    """Whether a ``for`` loop visits ``node``: a range or an iterator without closures."""
    while True:
        if isinstance(node, RangeNode):
            return True
        call = _method(node)
        if call is None or call[1] not in _ADAPTERS:
            return False
        if call[1] in _SOURCES and _method(call[0]) is None:
            return True
        node = call[0]


def _held_literal(node):
    """The call ``x.iter()`` of the iterator ``node`` where ``x`` is an array literal or a block, else ``None``."""
    while (call := _method(node)) is not None:
        if call[1] in _SOURCES and isinstance(call[0], (ArrayNode, BlockNode)):
            return node
        node = call[0]
    return None


def _closure(node, count):
    """``node`` where it is a closure with ``count`` parameters that a block can stand for."""
    if (
        isinstance(node, ClosureNode)
        and len(node.params) == count
        and not node.is_async
        and not any(isinstance(inner, TryNode) for inner in nodes_below(node.body))
    ):
        return node
    return None


def _plain(pattern):
    """``pattern`` without its references: the loop's variable is the element itself."""
    while isinstance(pattern, ReferenceNode):
        pattern = pattern.expression
    if isinstance(pattern, TupleNode):
        return TupleNode([_plain(element) for element in pattern.elements])
    return pattern


def _lets(pattern, value):
    """``let pattern = value;``, one for each part of a tuple."""
    parts = _parts(pattern, value)
    if parts is None:
        return [LetNode(pattern, value)]
    return [LetNode(name, part, is_mutable=True) for name, part in parts.items()]


def _parts(pattern, value):
    """``{a: x, b: y}`` for the pattern ``(a, b)`` and the variables ``(x, y)``, or ``None``."""
    if isinstance(pattern, str) and isinstance(value, str):
        return {} if pattern == "_" else {pattern: value}
    if not (
        isinstance(pattern, TupleNode)
        and isinstance(value, TupleNode)
        and len(pattern.elements) == len(value.elements)
    ):
        return None
    parts = {}
    for name, part in zip(pattern.elements, value.elements):
        own = _parts(name, part)
        if own is None:
            return None
        parts.update(own)
    return parts


def _greater(closure):
    """``|a, b| a > b`` for ``|a, b| a.partial_cmp(b).unwrap()``, or ``None``."""
    order = _method(closure.body) if closure is not None else None
    if order is not None and order[1] == "unwrap":
        order = _method(order[0])
    if order is None or order[1] not in _COMPARISONS or len(order[3]) != 1:
        return None
    closure = copy.copy(closure)
    closure.body = BinaryOpNode(order[0], ">", _plain(order[3][0]))
    return closure


class _Expansion:
    def __init__(self, function):
        self.function = function
        self.counter = [0]
        self.count = 0
        self.types = {}
        self.arrays = {}

    def run(self):
        body = self.function.body
        nodes = list(nodes_below(body))
        if not any(isinstance(node, (FunctionCallNode, ForNode)) for node in nodes):
            return
        self.find_arrays(nodes)
        for node in nodes:
            if isinstance(node, LetNode) and node.vtype:
                self.types[id(node.value)] = node.vtype
            elif isinstance(node, ReturnNode):
                self.types[id(node.value)] = self.function.return_type
        if isinstance(body, list) and body:
            self.types[id(body[-1])] = self.function.return_type
        self.replaced(body)

    def find_arrays(self, nodes):
        """Collect the arrays and slices that one declaration of the function names, with their lengths."""
        declared = [
            (parameter.name, _array_length(str(parameter.vtype)))
            for parameter in self.function.params or []
        ]
        for node in nodes:
            if isinstance(node, LetNode) and isinstance(node.name, str):
                length = _array_length(str(node.vtype)) if node.vtype else None
                if isinstance(node.value, ArrayNode):
                    length = str(node.value.size or len(node.value.elements))
                declared.append((node.name, length))
        for name, length in declared:
            self.arrays[name] = None if name in self.arrays else length

    def length(self, node):
        """The length of the array ``node``, ``""`` for a slice, and ``None`` for anything else."""
        node = _plain(node)
        return self.arrays.get(node) if isinstance(node, str) else None

    def replaced(self, value):
        if isinstance(value, list):
            value[:] = [self.replaced(item) for item in value]
        elif isinstance(value, tuple):
            return tuple(self.replaced(item) for item in value)
        elif isinstance(value, ASTNode):
            for field, item in list(vars(value).items()):
                if isinstance(item, (list, tuple, ASTNode)):
                    setattr(value, field, self.replaced(item))
            if isinstance(value, BlockNode):
                value.returns_value = value.expression
            if isinstance(value, ForNode):
                return self.loop(value)
            value = _slice(value)
            return self.array_call(value) or self.consumed(value) or value
        return value

    def name(self, purpose):
        self.count += 1
        return f"cgl_{purpose}_{self.count}"

    def loop(self, loop):
        """``for x in v.iter().map(f) { .. }`` over ``v.iter()``."""
        source, stages = self.stages(loop.iterable)
        if source is None or not stages:
            return loop
        body = loop.body if isinstance(loop.body, list) else [loop.body]
        if any(name == "flatten" for name, _closure_of in stages) and (
            loop.label or any(isinstance(node, BreakNode) for node in nodes_below(body))
        ):
            # A ``break`` would leave only the row.
            return loop
        return self.visit(
            source,
            stages,
            lambda item: [*_lets(loop.pattern, item), *body],
            loop.label,
        )

    def stages(self, node):
        """``(source, [(method, closure), ..])`` of an iterator, or ``(None, [])``."""
        stages = []
        while not _is_source(node):
            call = _method(node)
            if call is None:
                return None, []
            node, name, _argument, arguments = call
            if name in _TRANSPARENT:
                continue
            if name == "flatten" and not arguments:
                stages.insert(0, (name, None))
                continue
            closure = _closure(arguments[0], 1) if len(arguments) == 1 else None
            if name not in _STAGES or closure is None:
                return None, []
            stages.insert(0, (name, closure))
        hidden, names = set(), [name for name, _closure in stages]
        if "flatten" in names and "take_while" in names:
            # Only the innermost loop would end.
            return None, []
        for _name, closure in stages:
            if closure is None:
                continue
            # A name that an earlier closure binds would hide a captured variable of a later one.
            if hidden & (set(used_names(closure.body)) - set(bound_names(closure))):
                return None, []
            hidden |= {
                word
                for parameter in closure.params
                for word in used_names(parameter.pattern)
            }
        return node, stages

    def visit(self, source, stages, consume, label=None, pattern=None):
        """The loop over ``source`` that gives ``consume`` each element that ``stages`` let through."""
        item = pattern
        if pattern is None:
            closure = stages[0][1] if stages else None
            shape = _plain(closure.params[0].pattern) if closure else None
            item = pattern = self.pattern_like(shape)
        return ForNode(pattern, source, self.body(stages, item, consume), label)

    def pattern_like(self, shape):
        if isinstance(shape, TupleNode):
            return TupleNode([self.pattern_like(part) for part in shape.elements])
        return self.name("item")

    def body(self, stages, item, consume):
        if not stages:
            return consume(item)
        (name, closure), rest = stages[0], stages[1:]
        if name == "flatten":
            row = FunctionCallNode(MemberAccessNode(item, "iter"), [])
            return [self.visit(row, rest, consume)]
        value = self.value(closure, [item])
        if name == "map":
            if isinstance(value, TupleNode):
                # The parts of a tuple are variables of their own, so it needs no structure.
                parts = [self.name("item") for _part in value.elements]
                lets = [LetNode(part, x) for part, x in zip(parts, value.elements)]
                return [*lets, *self.body(rest, TupleNode(parts), consume)]
            result = self.name("item")
            return [LetNode(result, value), *self.body(rest, result, consume)]
        if name == "filter":
            return [IfNode(value, self.body(rest, item, consume))]
        if name == "take_while":
            leave = IfNode(UnaryOpNode("!", value), [BreakNode()])
            return [leave, *self.body(rest, item, consume)]
        result = self.name("item")
        condition = LetPatternConditionNode(FunctionCallNode("Some", [result]), value)
        return [IfNode(condition, self.body(rest, result, consume))]

    def value(self, closure, arguments):
        """What ``closure``, or the function of that name, gives for ``arguments``."""
        if not isinstance(closure, ClosureNode):
            return FunctionCallNode(closure, list(arguments))
        closure = copy.deepcopy(closure)
        arguments = copy.deepcopy(arguments)
        fixed = set(bound_names(closure.body)) | written_names(closure.body)
        parts = {}
        for parameter in closure.params:
            parameter.pattern = _plain(parameter.pattern)
        for argument, parameter in list(zip(arguments, closure.params)):
            own = _parts(parameter.pattern, argument)
            if own is not None and not own.keys() & fixed:
                parts.update(own)
                closure.params.remove(parameter)
                arguments.remove(argument)
        closure.body = substituted(closure.body, parts)
        return closure_value(closure, arguments, self.counter)

    def consumed(self, node):
        """The block that stands for ``node``, a call that uses up an iterator, or ``None``."""
        call = _method(node)
        if (
            call is not None
            and call[1] == "contains"
            and isinstance(call[0], RangeNode)
        ):
            return self.within(call[0], *call[3])
        if call is None or _CONSUMERS.get(call[1]) != len(call[3]):
            return None
        held = _held_literal(call[0])
        if held is not None:
            # ``[a, b].iter().sum()`` goes over a variable with these elements.
            array = self.name("array")
            let = LetNode(array, held.name.object)
            held.name.object = array
            block = self.consumed(node)
            if block is None:
                held.name.object = let.value
                return None
            block.statements.insert(0, let)
            return block
        iterator, name, type_name, arguments = call
        source, stages = self.stages(iterator)
        if source is None:
            return None
        if name == "for_each":
            return self.for_each(source, stages, arguments[0])
        if name == "fold":
            return self.fold(source, stages, *arguments, self.types.get(id(node)))
        if name in {"sum", "product"}:
            type_name = type_name or self.types.get(id(node))
            return self.accumulated(source, stages, name, type_name)
        if name == "count":
            total = self.name("count")
            return self.block(
                total,
                "0",
                "usize",
                self.visit(
                    source, stages, lambda _item: [AssignmentNode(total, "1", "+=")]
                ),
            )
        if name == "reduce" or name.startswith(("min", "max")):
            return self.selected(source, stages, name, *arguments)
        closure = _closure(arguments[0], 1)
        in_rows = any(stage == "flatten" for stage, _closure_of in stages)
        if closure is None or (in_rows and name not in ("any", "all")):
            return None
        return self.search(source, stages, name, closure)

    def array_call(self, node):
        """``array::from_fn(f)``, ``a.map(f)``, ``a.contains(&x)``, ``a.first()`` and ``a.last()``, or ``None``."""
        if isinstance(node, FunctionCallNode) and node.name in _FROM_FUNCTION:
            length = _array_length(str(self.types.get(id(node))))
            closure = _closure(node.args[0], 1) if len(node.args) == 1 else None
            if length and closure is not None:
                return self.filled(length, lambda index: self.value(closure, [index]))
            return None
        call = _method(node)
        if call is not None and call[1] == "map" and isinstance(call[0], ArrayNode):
            elements = call[0].elements
            closure = _closure(call[3][0], 1)
            if call[0].size or closure is None or len(elements) > _WRITTEN_OUT:
                return None
            names = [self.name("item") for _element in elements]
            block = BlockNode(
                [
                    LetNode(name, self.value(closure, [element]))
                    for name, element in zip(names, elements)
                ],
                ArrayNode(list(names)),
            )
            block.returns_value = block.expression
            return block
        length = self.length(call[0]) if call is not None else None
        if length is None:
            return None
        array, name, _argument, arguments = _plain(call[0]), *call[1:]
        if name == "map" and length and _closure(arguments[0], 1):
            return self.filled(
                length,
                lambda index: self.value(arguments[0], [ArrayAccessNode(array, index)]),
            )
        if name == "contains" and len(arguments) == 1:
            item = self.name("item")
            test = BinaryOpNode(item, "==", _plain(arguments[0]))
            source = FunctionCallNode(MemberAccessNode(array, "iter"), [])
            parameter = ClosureParameterNode(item)
            return self.search(source, [], "any", ClosureNode([parameter], test))
        if name in {"first", "last"} and length not in {"", "0"}:
            index = "0" if name == "first" else BinaryOpNode(length, "-", "1")
            return FunctionCallNode("Some", [ArrayAccessNode(array, index)])
        return None

    def filled(self, length, element):
        """The array of ``length`` elements that ``element`` computes from their indices, in order."""
        array, index = self.name("array"), self.name("index")
        return self.block(
            array,
            ArrayNode([element("0")], length),
            None,
            ForNode(
                index,
                RangeNode("1", length),
                [AssignmentNode(ArrayAccessNode(array, index), element(index))],
            ),
        )

    def within(self, bounds, value):
        """``(a..b).contains(&x)`` as ``x >= a && x < b``."""
        value = _plain(value)
        name = value if isinstance(value, str) else self.name("item")
        tests = []
        if bounds.start is not None:
            tests.append(BinaryOpNode(name, ">=", bounds.start))
        if bounds.end is not None:
            operator = "<=" if bounds.inclusive else "<"
            tests.append(BinaryOpNode(name, operator, bounds.end))
        test = BinaryOpNode(tests[0], "&&", tests[-1]) if len(tests) > 1 else tests[0]
        return test if name is value else BlockNode([LetNode(name, value)], test)

    def for_each(self, source, stages, closure):
        closure = _closure(closure, 1)
        if closure is None or _returns(closure.body):
            return None
        body = closure.body
        if isinstance(body, BlockNode):
            body = [*body.statements, *([body.expression] if body.expression else [])]
        body = body if isinstance(body, list) else [body]
        if not stages:
            # The parameter may be a reference that the body writes through.
            return self.statement(
                self.visit(
                    source,
                    [],
                    lambda _item: body,
                    pattern=_plain(closure.params[0].pattern),
                )
            )
        pattern = _plain(closure.params[0].pattern)
        return self.statement(
            self.visit(source, stages, lambda item: [*_lets(pattern, item), *body])
        )

    @staticmethod
    def statement(loop):
        return BlockNode([loop])

    def fold(self, source, stages, first, closure, type_name):
        if isinstance(closure, ClosureNode):
            closure = _closure(closure, 2)
        elif not isinstance(closure, str):
            closure = None
        if closure is None:
            return None
        total = self.name("total")
        return self.block(
            total,
            first,
            type_name,
            self.visit(
                source,
                stages,
                lambda item: [
                    AssignmentNode(total, self.value(closure, [total, item]))
                ],
            ),
        )

    def accumulated(self, source, stages, name, type_name):
        text = str(type_name or "").strip()
        zero = name == "sum"
        if text in _FLOATS:
            first = f"0.0{text}" if zero else f"1.0{text}"
        elif text in _INTEGERS:
            first = "0" if zero else "1"
        elif _VECTOR.fullmatch(text):
            first = f"{text}::ZERO" if zero else f"{text}::ONE"
        else:
            return None
        total = self.name("total")
        operator = "+=" if zero else "*="
        return self.block(
            total,
            first,
            text,
            self.visit(
                source, stages, lambda item: [AssignmentNode(total, item, operator)]
            ),
        )

    def selected(self, source, stages, name, closure=None):
        """``min``, ``max``, their forms with a key or an order, and ``reduce``, which are ``None`` without elements."""
        found, best = self.name("found"), self.name("best")
        parts = _closure(closure, 1 if name.endswith("key") else 2) if closure else None
        if name == "reduce" and isinstance(closure, str):
            parts = closure
        if name.endswith("_by"):
            parts = _greater(parts)
        if closure and parts is None:
            return None

        def consume(item):
            keep = AssignmentNode(found, FunctionCallNode("Some", [item]))
            if name == "reduce":
                joined = FunctionCallNode("Some", [self.value(parts, [best, item])])
                chosen = [AssignmentNode(found, joined)]
            else:
                # The first of equal minima and the last of equal maxima.
                smaller = name.startswith("min")
                if name.endswith("_by"):
                    test = self.value(parts, [best, item])
                    test = test if smaller else UnaryOpNode("!", test)
                else:
                    pair = item, best
                    if parts is not None:
                        pair = [self.value(parts, [value]) for value in pair]
                    test = BinaryOpNode(pair[0], "<" if smaller else ">=", pair[1])
                chosen = [IfNode(test, [keep])]
            known = LetPatternConditionNode(FunctionCallNode("Some", [best]), found)
            return [IfNode(known, chosen, [copy.deepcopy(keep)])]

        pattern = None
        if not stages and parts is not None and not isinstance(parts, str):
            pattern = self.pattern_like(_plain(parts.params[-1].pattern))
        return self.block(
            found,
            NonePath("None"),
            None,
            self.visit(source, stages, consume, pattern=pattern),
        )

    def search(self, source, stages, name, closure):
        """``any``, ``all``, ``find`` and ``position``, which stop at the element that decides them."""
        found = self.name("found")
        if not stages:
            # The closure's own pattern names the parts of an element, as in ``|(i, x)|``.
            shape = self.pattern_like(_plain(closure.params[0].pattern))
        else:
            shape = None
        if name in {"any", "all"}:
            first, type_name = ("false" if name == "any" else "true"), "bool"
            last = "true" if name == "any" else "false"
        else:
            first = type_name = last = None
            first = NonePath("None")
        index = self.name("index") if name == "position" else None

        def consume(item):
            test = self.value(closure, [item])
            if name == "all":
                test = UnaryOpNode("!", test)
            result = last or FunctionCallNode("Some", [index or item])
            statements = [
                IfNode(test, [AssignmentNode(found, result), BreakNode()]),
            ]
            if index:
                statements.append(AssignmentNode(index, "1", "+="))
            return statements

        loop = self.visit(source, stages, consume, pattern=shape)
        block = self.block(found, first, type_name, loop)
        if index:
            block.statements.insert(0, LetNode(index, "0", "usize", True))
        return block

    @staticmethod
    def block(name, first, type_name, loop):
        return BlockNode([LetNode(name, first, type_name, True), loop], name)
