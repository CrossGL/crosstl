"""Rust's checked reads of slices and arrays, ``a.get(i)``, as comparisons of the index with the length.

``if let Some(x) = a.get(i)`` becomes ``if i < a.len() { let x = a[i]; .. }``, and ``a.get(i).unwrap_or(&d)`` becomes
``if i < a.len() { a[i] } else { d }``. ``while let``, ``get_mut``, ``first``, ``last``, ``unwrap``, ``is_some`` and
``is_none`` follow the same way (slice::get, slice::first). A lookup whose ``Option`` is kept becomes
``if i < a.len() { Some(a[i]) } else { None }``. The variable that ``get_mut`` binds stands for the element itself.

A lookup with a range, and one in a value that may be of another type than an array, stay as they are.
"""

from __future__ import annotations

import copy

from ..common_ast import ArrayAccessNode, ASTNode, FunctionCallNode, MemberAccessNode
from .closure_calls import _names as used_names
from .closure_calls import _substituted as substituted
from .closure_calls import bound_names, function_bodies, nodes_below
from .iterator_calls import _array_length, _plain
from .RustAst import (
    ArrayNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    ConditionChainNode,
    IfNode,
    LetNode,
    LetPatternConditionNode,
    NonePath,
    RangeNode,
    TernaryOpNode,
    TupleNode,
    WhileNode,
)

__all__ = ["expand_slice_lookups"]

_LOOKUPS = {"get": 1, "get_mut": 1, "first": 0, "first_mut": 0, "last": 0}
_LOOKUPS["last_mut"] = 0
_PLAIN_NODES = (ArrayAccessNode, BinaryOpNode, CastNode, MemberAccessNode)


def expand_slice_lookups(program) -> None:
    """Write the checked reads in the functions of ``program`` as comparisons."""
    functions = list(function_bodies(program))
    own = {str(function.name) for function in functions}
    for function in functions:
        _Lookups(function, own).run()


def _method(node):
    """``(object, method, arguments)`` of a method call, else ``None``."""
    if isinstance(node, FunctionCallNode) and isinstance(node.name, MemberAccessNode):
        return node.name.object, str(node.name.member), node.args
    return None


def _some_pattern(pattern):
    """The pattern in ``Some(pattern)``, else ``None``."""
    if isinstance(pattern, FunctionCallNode) and pattern.name == "Some":
        return _plain(pattern.args[0]) if len(pattern.args) == 1 else None
    return None


def _is_plain(index):
    """Whether ``index`` can be read twice: it calls nothing."""
    return isinstance(index, (str, int)) or (
        isinstance(index, _PLAIN_NODES)
        and all(isinstance(node, _PLAIN_NODES) for node in nodes_below(index))
    )


class _Lookups:
    def __init__(self, function, own):
        self.function = function
        self.own = own
        self.arrays = set()
        self.count = 0

    def run(self):
        nodes = list(nodes_below(self.function.body))
        if not any(self.is_named(node) for node in nodes):
            return
        for parameter in self.function.params or []:
            if _array_length(str(parameter.vtype)) is not None:
                self.arrays.add(parameter.name)
        other = set()
        for node in nodes:
            if not isinstance(node, LetNode) or not isinstance(node.name, str):
                continue
            declared = _array_length(str(node.vtype)) if node.vtype else None
            is_array = declared is not None or isinstance(node.value, ArrayNode)
            (self.arrays if is_array else other).add(node.name)
        self.arrays -= other
        self.replaced(self.function.body)

    def is_named(self, node):
        call = _method(node)
        return call is not None and (call[1] in _LOOKUPS or call[1] == "is_empty")

    def lookup(self, node):
        """``(array, index, condition, is mutable)`` of the lookup ``node``, else ``None``."""
        call = _method(node)
        while call is not None and call[1] in {"copied", "cloned"} and not call[2]:
            call = _method(call[0])
        if call is None or _LOOKUPS.get(call[1]) != len(call[2]) or call[1] in self.own:
            return None
        array, name = _plain(call[0]), call[1]
        if not self.is_array(array):
            return None
        length = self.length(array)
        if name.startswith("get"):
            index = call[2][0]
            if isinstance(index, RangeNode) or not _is_plain(index):
                return None
            # ``usize`` wraps below zero to an index above every length, which a signed one would not.
            tested = copy.deepcopy(index)
            if not str(index).isdigit():
                tested, length = CastNode("u32", tested), CastNode("u32", length)
            condition = BinaryOpNode(tested, "<", length)
        else:
            index = "0" if name.startswith("first") else BinaryOpNode(length, "-", "1")
            condition = BinaryOpNode(copy.deepcopy(length), ">", "0")
        return array, index, condition, name.endswith("mut")

    def is_array(self, array):
        if isinstance(array, str):
            return array in self.arrays
        return isinstance(array, MemberAccessNode) and _is_plain(array)

    @staticmethod
    def length(array):
        return FunctionCallNode(MemberAccessNode(copy.deepcopy(array), "len"), [])

    def replaced(self, value):
        if isinstance(value, list):
            value[:] = [self.replaced(item) for item in value]
        elif isinstance(value, tuple):
            return tuple(self.replaced(item) for item in value)
        elif isinstance(value, ASTNode):
            if isinstance(value, (IfNode, WhileNode)):
                self.condition(value)
            for field, item in list(vars(value).items()):
                if isinstance(item, (list, tuple, ASTNode)):
                    setattr(value, field, self.replaced(item))
            if isinstance(value, BlockNode):
                value.returns_value = value.expression
            return self.call(value)
        return value

    def condition(self, node):
        """``if let Some(x) = a.get(i)`` and ``while let``, also among conditions that ``&&`` joins."""
        chain = node.condition
        operands = (
            list(chain.operands) if isinstance(chain, ConditionChainNode) else [chain]
        )
        first = []
        for place, operand in enumerate(operands):
            if not isinstance(operand, LetPatternConditionNode):
                continue
            pattern = _some_pattern(operand.pattern)
            found = self.lookup(operand.expression)
            if found is None or not isinstance(pattern, (str, TupleNode)):
                continue
            array, index, condition, is_mutable = found
            later = operands[place + 1 :]
            element = ArrayAccessNode(array, index)
            body = node.if_body if isinstance(node, IfNode) else node.body
            if later and not isinstance(pattern, str):
                continue
            if is_mutable:
                bound = set(bound_names(body))
                if not isinstance(pattern, str) or bound & {
                    pattern,
                    *used_names(element),
                }:
                    continue
                self.count += 1
                position = f"cgl_index_{self.count}"
                first.append(LetNode(position, index))
                self.set_body(
                    node,
                    substituted(body, {pattern: ArrayAccessNode(array, position)}),
                )
            elif pattern != "_":
                first.append(LetNode(pattern, element))
            operands[place] = condition
            if later and pattern != "_":
                operands[place + 1 :] = substituted(later, {pattern: element})
        if first or operands != (
            chain.operands if isinstance(chain, ConditionChainNode) else [chain]
        ):
            node.condition = self.joined(operands)
            body = node.if_body if isinstance(node, IfNode) else node.body
            self.set_body(node, self.led(first, body))

    @staticmethod
    def set_body(node, body):
        setattr(node, "if_body" if isinstance(node, IfNode) else "body", body)

    @staticmethod
    def led(first, body):
        """``body`` after the statements ``first``."""
        if isinstance(body, BlockNode):
            block = BlockNode([*first, *body.statements], body.returns_value)
            block.expression = body.expression
            return block
        return [*first, *(body if isinstance(body, list) else [body])]

    @staticmethod
    def joined(operands):
        if len(operands) == 1:
            return operands[0]
        if any(isinstance(item, LetPatternConditionNode) for item in operands):
            return ConditionChainNode(operands)
        joined = operands[0]
        for operand in operands[1:]:
            joined = BinaryOpNode(joined, "&&", operand)
        return joined

    def call(self, node):
        """A call on a lookup, or the lookup itself, or ``node``."""
        call = _method(node)
        if call is None:
            return node
        subject, name, arguments = call
        if name == "is_empty" and not arguments and name not in self.own:
            array = _plain(subject)
            if self.is_array(array):
                return BinaryOpNode(self.length(array), "==", "0")
        found = self.lookup(node)
        if found is not None:
            array, index, condition, is_mutable = found
            if is_mutable:
                return node
            some = FunctionCallNode("Some", [ArrayAccessNode(array, index)])
            return TernaryOpNode(condition, some, NonePath("None"))
        return self.unwrapped(node, subject, name, arguments)

    @staticmethod
    def unwrapped(node, subject, name, arguments):
        """``node`` where its subject is a lookup that :meth:`call` has already written."""
        while (inner := _method(subject)) is not None:
            if inner[1] not in {"copied", "cloned"} or inner[2]:
                return node
            subject = inner[0]
        if not (
            isinstance(subject, TernaryOpNode)
            and isinstance(subject.false_expr, NonePath)
            and isinstance(subject.true_expr, FunctionCallNode)
            and subject.true_expr.name == "Some"
            and isinstance(subject.true_expr.args[0], ArrayAccessNode)
        ):
            return node
        element = subject.true_expr.args[0]
        if name in {"unwrap", "expect", "unwrap_unchecked"}:
            return element
        if name == "unwrap_or" and len(arguments) == 1:
            other = _plain(arguments[0])
            if _is_plain(other):
                return TernaryOpNode(subject.condition, element, other)
        if name in {"is_some", "is_none"} and not arguments:
            condition = subject.condition
            if name == "is_none":
                operator = ">=" if condition.op == "<" else "<="
                return BinaryOpNode(condition.left, operator, condition.right)
            return condition
        return node
