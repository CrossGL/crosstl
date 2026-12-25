"""Function templates with a variable number of arguments in CUDA and HIP programs.

``template <typename T, typename... R> T largest(T a, R... r)`` stands for a function of each number of arguments.
:func:`expanded` writes the template for one of them, with a parameter for each element of the pack::

    template <typename T, typename R_0, typename R_1> T largest(T a, R_0 r_0, R_1 r_1)

so that :mod:`.template_instances` instantiates it as any other one. In the body, a pattern before ``...`` becomes a
list of its copies ([temp.variadic]), ``sizeof...(r)`` the number of elements, and a fold expression the operators
between them. An ``if`` that compares that number keeps the branch it takes, since the other one may call the
template with fewer arguments than it has.
"""

from __future__ import annotations

import copy
import operator
import re
from dataclasses import replace

from ..common_ast import BinaryOpNode, FunctionCallNode, IfNode, ReturnNode, UnaryOpNode
from .function_templates import template_parameters
from .record_types import walk

__all__ = ["expanded", "pack_length", "takes_arguments"]

_HIP_EXPANSION = "__hip_pack_expand__"
_FOLD = "cuda_fold_expression"
_WORD = re.compile(r"\b[A-Za-z_]\w*\b")
_OPERATOR = r"(<<|>>|&&|\|\||[=!<>]=|[-+*/%&|^]=?|[<>=,])"
_LEFT_OPERATOR = re.compile(_OPERATOR + r"\s*$")
_RIGHT_OPERATOR = re.compile(r"\s*" + _OPERATOR)
_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
# What a fold over no elements gives ([temp.variadic]p9).
_EMPTY = {"&&": "true", "||": "false"}


def _parameter(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name") or ""), str(parameter.get("type") or "")
    return str(parameter.name or ""), str(parameter.vtype or "")


def _is_pack(parameter):
    return _parameter(parameter)[1].rstrip().endswith("...")


def takes_arguments(function, count):
    """Whether a call of ``function`` can have ``count`` arguments."""
    parameters = list(function.params or [])
    if parameters and _is_pack(parameters[-1]):
        return count >= len(parameters) - 1
    return count == len(parameters)


def pack_length(function, given, arguments):
    """How many elements the pack of the template ``function`` has in a call, or ``None``."""
    items = template_parameters(function) or []
    parameters = list(function.params or [])
    packs = [item for item in items if item.pack]
    if len(packs) != 1 or not packs[0].name or not items[-1].pack:
        return None
    if any(map(_is_pack, parameters)):
        if not _is_pack(parameters[-1]) or sum(map(_is_pack, parameters)) != 1:
            return None
        count = len(arguments) - len(parameters) + 1
    else:
        count = len(given) - len(items) + 1
    return count if count >= 0 else None


def expanded(function, count, parsed):
    """The template ``function`` for ``count`` elements in its pack, or ``None`` where its body has another use.

    ``parsed(source)`` gives the functions of a source text, for the patterns of fold expressions.
    """
    made = copy.deepcopy(function)
    *items, pack = template_parameters(function)
    names = [pack.name]
    parameters = []
    for parameter in made.params or []:
        if not _is_pack(parameter):
            parameters.append(parameter)
            continue
        name, vtype = _parameter(parameter)
        names.append(name)
        for index in range(count):
            element = copy.deepcopy(parameter)
            text = _renamed(vtype.rstrip()[:-3].strip(), [pack.name], index)
            if isinstance(element, dict):
                element["name"], element["type"] = f"{name}_{index}", text
            else:
                element.name, element.vtype = f"{name}_{index}", text
            parameters.append(element)
    made.params = parameters
    made.template_parameters = [
        *items,
        *(replace(pack, name=f"{pack.name}_{i}", pack=False) for i in range(count)),
    ]
    writer = _Expansion([name for name in names if name], count, parsed)
    made.body = writer.statements(made.body)
    return None if writer.failed or writer.mentions(made.body) else made


def _renamed(value, names, index):
    """A copy of ``value`` with the element ``index`` for each of the packs ``names``."""

    def text(value):
        return _WORD.sub(lambda m: f"{m[0]}_{index}" if m[0] in names else m[0], value)

    def renamed(value):
        if isinstance(value, str):
            return text(value)
        if isinstance(value, (list, tuple)):
            return type(value)(renamed(item) for item in value)
        for field, item in list(getattr(value, "__dict__", {}).items()):
            if field != "member":
                setattr(value, field, renamed(item))
        return value

    return renamed(copy.deepcopy(value))


def _expansion(node):
    """The pattern of ``pattern...``, or ``None``."""
    if isinstance(node, UnaryOpNode) and node.op == "post...":
        return node.operand
    if isinstance(node, FunctionCallNode) and node.name == _HIP_EXPANSION:
        return node.args[0]
    return None


def _pattern(node):
    """``node`` without the ``...`` that ends it, which the parsers attach to its last operand, or ``None``."""
    found = _expansion(node)
    if found is not None:
        return found
    for field in ("right", "operand", "expression", "false_expr"):
        value = getattr(node, field, None)
        if value is not None and not isinstance(value, (str, list)):
            found = _pattern(value)
            if found is not None:
                made = copy.copy(node)
                setattr(made, field, found)
                return made
    return None


class _Expansion:
    def __init__(self, names, count, parsed):
        self.names, self.count, self.parsed = names, count, parsed
        self.lists = re.compile(rf"\b({'|'.join(map(re.escape, names))})\s*\.\.\.")
        self.failed = False

    def mentions(self, value):
        """Whether ``value`` still names the pack."""
        if isinstance(value, str):
            return any(word in self.names for word in _WORD.findall(value))
        if isinstance(value, (list, tuple)):
            return any(map(self.mentions, value))
        return any(
            self.mentions(item)
            for field, item in getattr(value, "__dict__", {}).items()
            if field != "member"
        )

    def statements(self, body):
        if not isinstance(body, list):
            return self.value(body)
        made = []
        for item in body:
            fold = self.fold_parts(item)
            if fold is not None and fold[1] == ",":
                made.extend(self.operands(*fold))
                continue
            item = self.value(item)
            made.extend(item if isinstance(item, list) else [item])
        return made

    def value(self, value):
        if isinstance(value, str):
            return self.lists.sub(
                lambda m: ", ".join(f"{m[1]}_{i}" for i in range(self.count)), value
            )
        if isinstance(value, tuple):
            return tuple(map(self.value, value))
        if isinstance(value, list):
            made = []
            for item in value:
                pattern = None if isinstance(item, (str, list)) else _pattern(item)
                if pattern is None:
                    made.append(self.value(item))
                else:
                    made.extend(
                        self.value(_renamed(pattern, self.names, index))
                        for index in range(self.count)
                    )
            return made
        if not hasattr(value, "__dict__"):
            return value
        if (
            isinstance(value, FunctionCallNode)
            and _expansion(value.name) == "sizeof"
            and len(value.args) == 1
            and value.args[0] in self.names
        ):
            return str(self.count)
        fold = self.fold_parts(value)
        if fold is not None:
            return self.folded(*fold)
        for field, item in list(vars(value).items()):
            if field == "member":
                continue
            statements = field.endswith("body") or field == "statements"
            made = (self.statements if statements else self.value)(item)
            setattr(value, field, made)
        return self.taken_branch(value) if isinstance(value, IfNode) else value

    # Fold expressions ----------------------------------------------------------------------------------------------
    def fold_parts(self, node):
        """``(pattern, operator, first, last, from_left)`` of a fold expression, whose operands can be ``None``."""
        if not isinstance(node, FunctionCallNode) or node.name != _FOLD:
            return None
        text = str(node.args[0]).strip()[1:-1]
        left, _dots, right = text.partition("...")
        before, after = _LEFT_OPERATOR.search(left), _RIGHT_OPERATOR.match(right)
        if before is None and after is None:
            self.failed = True
            return None
        sign = (before or after)[1]
        left = left[: before.start()].strip() if before else ""
        right = right[after.end() :].strip() if after else ""
        if left and self.mentions(left):
            return left, sign, None, right or None, False
        return right, sign, left or None, None, True

    def operands(self, pattern, _sign, first, last, _from_left):
        nodes = [
            self.expression(_renamed(pattern, self.names, index))
            for index in range(self.count)
        ]
        if first is not None:
            nodes.insert(0, self.expression(first))
        if last is not None:
            nodes.append(self.expression(last))
        return nodes

    def folded(self, pattern, sign, first, last, from_left):
        nodes = self.operands(pattern, sign, first, last, from_left)
        if not nodes:
            self.failed = self.failed or sign not in _EMPTY
            return _EMPTY.get(sign, "0")
        # ``(E op ...)`` groups from the right, ``(... op E)`` from the left.
        if from_left:
            result = nodes[0]
            for node in nodes[1:]:
                result = BinaryOpNode(result, sign, node)
            return result
        result = nodes[-1]
        for node in reversed(nodes[:-1]):
            result = BinaryOpNode(node, sign, result)
        return result

    def expression(self, text):
        try:
            made = self.parsed(f"__device__ int f() {{ return {text}; }}")
        except SyntaxError:
            self.failed = True
            return "0"
        for node in walk(made):
            if isinstance(node, ReturnNode):
                return node.value
        self.failed = True
        return "0"

    # Branches ------------------------------------------------------------------------------------------------------
    def taken_branch(self, node):
        """The statements that ``node`` runs where its condition compares two numbers."""
        condition = node.condition
        if (
            len(getattr(node, "if_chain", None) or ()) > 1
            or getattr(node, "else_if_chain", None)
            or not isinstance(condition, BinaryOpNode)
            or condition.op not in _COMPARISONS
            or not str(condition.left).isdigit()
            or not str(condition.right).isdigit()
        ):
            return node
        taken = _COMPARISONS[condition.op](int(condition.left), int(condition.right))
        body = node.if_body if taken else node.else_body
        if body is None:
            return []
        return body if isinstance(body, list) else [body]
