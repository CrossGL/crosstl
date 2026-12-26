"""Hints to unroll a loop, or not to: ``@unroll``, ``@unroll(4)`` and ``@loop`` before a CrossGL loop.

| CrossGL | Metal | HLSL, Slang | SPIR-V | CUDA, HIP |
| --- | --- | --- | --- | --- |
| ``@unroll`` | ``#pragma clang loop unroll(full)`` | ``[unroll]`` | ``Unroll`` | ``#pragma unroll`` |
| ``@unroll(4)`` | ``#pragma clang loop unroll_count(4)`` | ``[unroll]`` | ``Unroll`` | ``#pragma unroll 4`` |
| ``@loop`` | ``#pragma clang loop unroll(disable)`` | ``[loop]`` | ``DontUnroll`` | ``#pragma unroll 1`` |

The names are HLSL's. The hint never changes what the loop computes: DXC rejects ``[unroll]`` on a loop whose number of
turns it cannot tell, and ``[unroll(4)]`` ends a longer loop after four turns, so HLSL and Slang output write
``[unroll]``, and only for a loop that counts between two constants and stays small
(:mod:`.semantics.unroll_sizes`). GLSL, WGSL and the other targets have no spelling
for the hint in the language itself, and leave it out.
"""

from __future__ import annotations

import functools
import re

from . import ast as A

__all__ = [
    "LOOP_CONTROL_NAMES",
    "LOOP_TURNS",
    "loop_attribute",
    "loop_control",
    "loop_hint",
    "directive_pragma_text",
    "emit_loop_hint",
    "hinted_loop",
    "source_loop_attribute",
    "pragma_loop_attribute",
    "spirv_loop_control",
    "turn_count",
    "words_loop_attribute",
    "writes_loop_control",
]

LOOP_CONTROL_NAMES = frozenset({"unroll", "loop"})
# Where a loop keeps the number of turns that semantics/unroll_sizes.py counted.
LOOP_TURNS = "loop_turns"
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_CLANG = re.compile(
    r"clang\s+loop\b.*?\b(unroll|unroll_count)\s*\(\s*(\w+)\s*\)", re.DOTALL
)
_PLAIN = re.compile(r"(unroll|nounroll)\b\s*(?:\(\s*(\d+)\s*\)|(\d+))?\s*$")
# DXC gives up on a loop with more turns, and reports an error.
_MOST_TURNS = 1024
_LOOP_LINE = re.compile(r"^([ \t]*)(?=(?:for|while|do)\b)", re.MULTILINE)


def loop_attribute(count=None, unroll=True):
    """The CrossGL spelling of a hint, with a space after it."""
    if not unroll:
        return "@loop "
    return "@unroll " if count is None else f"@unroll({count}) "


def directive_pragma_text(directive):
    """What follows ``#pragma`` in a directive line, or an empty text for another directive."""
    found = re.match(r"\s*#\s*pragma\b(.*)", _COMMENT.sub(" ", directive), re.DOTALL)
    return found.group(1) if found else ""


def words_loop_attribute(words):
    """The hint among the words of GLSL's ``[[unroll]]`` and ``[[dont_unroll]]``, or HLSL's ``[loop]``."""
    if "dont_unroll" in words or "loop" in words:
        return loop_attribute(unroll=False)
    return loop_attribute() if "unroll" in words else None


def pragma_loop_attribute(text):
    """The CrossGL hint of the text after ``#pragma``, or ``None`` when it is not about unrolling."""
    text = text.strip()
    clang = _CLANG.match(text)
    if clang is not None:
        name, value = clang.groups()
        if name == "unroll_count":
            return loop_attribute(value) if value.isdigit() else None
        if value in ("full", "enable"):
            return loop_attribute()
        return loop_attribute(unroll=False) if value == "disable" else None
    plain = _PLAIN.match(text)
    if plain is None:
        return None
    count = plain.group(2) or plain.group(3)
    if plain.group(1) == "nounroll" or count == "1":
        return loop_attribute(unroll=False)
    return loop_attribute(count)


def source_loop_attribute(attributes):
    """The CrossGL hint among the attributes ``[unroll]``, ``[unroll(4)]``, ``[loop]`` or ``[[dont_unroll]]``."""
    for attribute in attributes or []:
        if isinstance(attribute, dict):
            name, arguments = attribute.get("name"), attribute.get("arguments")
        else:
            name = getattr(attribute, "name", None)
            arguments = getattr(attribute, "arguments", None)
        name = str(name).lower()
        if name in ("loop", "dont_unroll"):
            return loop_attribute(unroll=False)
        if name in ("unroll", "forceunroll"):
            value = arguments[0] if arguments else None
            count = str(getattr(value, "value", value))
            return loop_attribute(count if count.isdigit() else None)
    return ""


def hinted_loop(attribute, statement):
    """``statement``, the one after a hint; a loop keeps the hint nearest to it."""
    name = type(statement).__name__
    if name.endswith(("ForNode", "WhileNode")) and not getattr(
        statement, "loop_attribute", None
    ):
        statement.loop_attribute = attribute
    return statement


def loop_control(node):
    """``("unroll", count or None)`` or ``("loop", None)`` for the hint of the loop ``node``, else ``None``."""
    for attribute in getattr(node, "attributes", None) or []:
        name = str(getattr(attribute, "name", "")).lower()
        if name == "loop":
            return "loop", None
        if name == "unroll":
            arguments = getattr(attribute, "arguments", None) or []
            value = getattr(arguments[0], "value", None) if arguments else None
            count = str(value) if str(value).isdigit() else None
            return "unroll", None if count is None else int(count)
    return None


def turn_count(node, number, may_write=None):
    """The turns of ``for (int i = 0; i < 8; i++)``, or alike, with a body that leaves ``i`` alone, else ``None``.

    ``may_write(node, name)`` tells whether ``node`` may change ``i``; without it, every call that takes ``i`` may.
    """
    may_write = may_write or _may_write
    if not isinstance(node, A.ForNode):
        return None
    init = node.init[0] if isinstance(node.init, list) and node.init else node.init
    condition, update = node.condition, node.update
    if not isinstance(init, A.VariableNode) or number(init.initial_value) is None:
        return None
    if (
        not isinstance(condition, A.BinaryOpNode)
        or condition.operator not in ("<", "<=", ">", ">=")
        or getattr(condition.left, "name", None) != init.name
        or number(condition.right) is None
    ):
        return None
    update = getattr(update, "expression", update)
    if isinstance(update, A.UnaryOpNode):
        rises, step = update.operator == "++", 1
        changed = update.operand
        if update.operator not in ("++", "--"):
            return None
    elif isinstance(update, A.AssignmentNode) and update.operator in ("+=", "-="):
        step = number(update.value)
        if step is None or step <= 0:
            return None
        rises, changed = update.operator == "+=", update.target
    else:
        return None
    if getattr(changed, "name", None) != init.name:
        return None
    if rises != condition.operator.startswith("<"):
        return None
    distance = number(condition.right) - number(init.initial_value)
    distance = max(distance if rises else -distance, 0) + condition.operator.endswith(
        "="
    )
    turns = -(-distance // step)
    if turns > _MOST_TURNS or any(
        may_write(item, init.name) for item in _nodes(node.body)
    ):
        return None
    return turns


def _nodes(body):
    for item in body if isinstance(body, list) else [body]:
        if isinstance(item, A.ASTNode):
            yield from item.walk()


def _may_write(node, name):
    if isinstance(node, A.AssignmentNode):
        return getattr(node.target, "name", None) == name
    if isinstance(node, A.UnaryOpNode):
        return (
            node.operator in ("++", "--", "&")
            and getattr(node.operand, "name", None) == name
        )
    if isinstance(node, A.FunctionCallNode):
        # The function may write its parameter.
        return any(getattr(item, "name", None) == name for item in node.arguments or [])
    return False


def loop_hint(node, target, number=None):
    """The spelling of the hint of the loop ``node`` for ``target``: a line before the loop, or ``None``.

    ``number`` returns the value of a constant integer expression, and ``None`` for any other.
    """
    control = loop_control(node)
    if control is None:
        return None
    kind, count = control
    if target in ("directx", "slang"):
        if kind == "loop":
            return "[loop]"
        turns = node.annotations.get(LOOP_TURNS)
        if turns is None:
            turns = turn_count(node, number)
        return None if turns is None else "[unroll]"
    if target == "cuda":
        if kind == "loop":
            return "#pragma unroll 1"
        return "#pragma unroll" if count is None else f"#pragma unroll {count}"
    if kind == "loop":
        return "#pragma clang loop unroll(disable)"
    if count is None:
        return "#pragma clang loop unroll(full)"
    return f"#pragma clang loop unroll_count({count})"


def emit_loop_hint(emit, node, target):
    """Write the hint of the loop ``node`` with ``emit``, just before the loop itself."""
    hint = loop_hint(node, target)
    if hint is not None:
        emit(hint)


def spirv_loop_control(node):
    """The Loop Control operand of ``OpLoopMerge``; ``PartialCount`` needs SPIR-V 1.4 and is left out."""
    control = loop_control(node)
    if control is None:
        return "None"
    return "DontUnroll" if control[0] == "loop" else "Unroll"


def _constant(generator, expression):
    """The integer that ``expression`` always has in the text of ``generator``, else ``None``."""
    from .codegen.array_utils import evaluate_literal_int_expression

    hidden = getattr(generator, "local_variable_types", None) or {}
    constants = getattr(generator, "literal_int_constants", None) or {}
    return evaluate_literal_int_expression(
        expression,
        {name: value for name, value in constants.items() if name not in hidden},
    )


def writes_loop_control(target):
    """Decorate a generator's method for a loop, so that the loop in its text gets the hint of its node."""

    def decorate(method):
        @functools.wraps(method)
        def generate(self, node, *arguments):
            text = method(self, node, *arguments)
            hint = loop_hint(node, target, functools.partial(_constant, self))
            if hint is None or not isinstance(text, str):
                return text
            return _LOOP_LINE.sub(
                lambda found: f"{found.group(1)}{hint}\n{found.group(1)}", text, count=1
            )

        return generate

    return decorate
