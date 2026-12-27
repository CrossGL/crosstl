"""OpenCL C's asynchronous copies between global and local memory (OpenCL C 3.0 section 6.15.11).

``async_work_group_copy(dst, src, count, event)`` and ``async_work_group_strided_copy(dst, src, count, stride,
event)`` start a copy that the whole work-group makes together, and return an event. ``wait_group_events(n, list)``
waits for it. No shading language has either, so :func:`expand_event_copies` writes the copy out, before the program
is imported:

- each work-item copies the elements ``k`` with ``k % group size`` equal to its own linear index, which writes every
  element once. The copy adds no barrier, as OpenCL C adds none: a program that fills the source in the same group
  has its own.
- waiting is a barrier for local and global memory. Every work-item reaches it, because the specification asks that
  of ``wait_group_events`` as it does of ``barrier``.
- the event itself has no state left, so its value is 0, and a variable that only named it goes.

A strided copy strides through the global side, which the address space of ``dst`` tells. A copy whose arguments have
side effects, or that is part of a larger expression evaluated under a condition, is left as it is, and the importer
refuses it.
"""

from __future__ import annotations

import copy
import re
from collections import Counter

from .address_spaces import declared_spaces, node_kind, pointer_space, strings, walk
from .OpenCLLexer import OpenCLLexer

__all__ = ["expand_event_copies"]

_COPIES = {"async_work_group_copy": 4, "async_work_group_strided_copy": 5}
_BODY_FIELDS = ("if_body", "else_body", "body", "statements")
_WAIT = "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);"
_COPY = """
for (size_t {k} = get_local_linear_id(); {k} < cgl_count;
     {k} += get_local_size(0) * get_local_size(1) * get_local_size(2))
    cgl_to = cgl_from;
"""
_PURE_CALL = re.compile(r"get_\w+|min|max|clamp|convert_\w+|as_\w+|sizeof")


def expand_event_copies(program) -> int:
    """Write out the asynchronous copies of ``program`` in place; returns how many."""
    functions = [
        node
        for node in program.statements or []
        if isinstance(getattr(node, "params", None), list)
        and getattr(node, "body", None) is not None
    ]
    defined = {function.name for function in functions}
    if defined & {*_COPIES, "wait_group_events"}:
        return 0
    count = 0
    for function in functions:
        if any(_is_call(node, _EVENT_CALLS) for node in walk(function.body)):
            expansion = _Expansion(program, function)
            expansion.fields(function)
            expansion.drop_unused_events(function)
            count += expansion.count
    return count


_EVENT_CALLS = frozenset({*_COPIES, "wait_group_events"})


def _is_call(node, names):
    return node_kind(node) == "FunctionCallNode" and node.name in names


def _parsed(text):
    # The parser module imports the converter's package, which imports this module.
    from .OpenCLParser import OpenCLParser

    source = f"void f() {{ {text} }}"
    return OpenCLParser(OpenCLLexer(source).tokenize()).parse().statements[0].body[0]


def _replace(value, names):
    """``value`` with each lone name in ``names`` replaced by a copy of its expression."""
    if isinstance(value, str):
        return copy.deepcopy(names[value]) if value in names else value
    if isinstance(value, list):
        return [_replace(item, names) for item in value]
    if hasattr(value, "__dict__"):
        name = getattr(value, "name", None)
        if node_kind(value) in ("IdentifierNode", "VariableNode") and name in names:
            return copy.deepcopy(names[name])
        for field, held in list(vars(value).items()):
            if field not in ("name", "op", "operator", "vtype", "source_location"):
                setattr(value, field, _replace(held, names))
    return value


def _is_repeatable(expression):
    """Whether ``expression`` has no side effects and is the same in every round of the copy."""
    for node in walk([expression]):
        kind = node_kind(node)
        if kind == "AssignmentNode":
            return False
        if kind == "FunctionCallNode" and not _PURE_CALL.fullmatch(str(node.name)):
            return False
        if "++" in str(getattr(node, "op", "")) or "--" in str(getattr(node, "op", "")):
            return False
    return True


class _Expansion:
    def __init__(self, program, function):
        self.count = 0
        self.names = set(strings(function))
        self.spaces = declared_spaces(program, function)

    # Statements ------------------------------------------------------------------------------------------------
    def fields(self, node):
        """Rewrite the statements that ``node`` holds. A list is changed in place, since two fields can share it."""
        replaced = {}
        for field in _BODY_FIELDS:
            held = getattr(node, field, None)
            if held is None or isinstance(held, str):
                continue
            if id(held) not in replaced:
                replaced[id(held)] = self.body(held)
            setattr(node, field, replaced[id(held)])
        for field in ("if_chain", "else_if_chain"):
            for index, (condition, held) in enumerate(getattr(node, field, None) or []):
                if id(held) not in replaced:
                    replaced[id(held)] = self.body(held)
                getattr(node, field)[index] = (condition, replaced[id(held)])
        for case in getattr(node, "cases", None) or []:
            self.fields(case)

    def body(self, held):
        if isinstance(held, list):
            held[:] = [made for item in held for made in self.statement(item)]
            return held
        made = self.statement(held)
        return made[0] if len(made) == 1 else made

    def statement(self, node):
        if _is_call(node, {"wait_group_events"}):
            return [_parsed(_WAIT)]
        if _is_call(node, _COPIES):
            made = self.copied(node)
            return [node] if made is None else [made]
        if not hasattr(node, "__dict__"):
            return [node]
        field = {"VariableNode": "value", "AssignmentNode": "right"}.get(
            node_kind(node)
        )
        if field is not None and _is_call(getattr(node, field), _COPIES):
            made = self.copied(getattr(node, field))
            if made is None:
                return [node]
            setattr(node, field, "0")
            return [made, node]
        self.fields(node)
        return [node]

    @staticmethod
    def drop_unused_events(function):
        used = Counter(strings(function.body))
        for node in [function, *walk(function.body)]:
            for field in _BODY_FIELDS:
                held = getattr(node, field, None)
                if isinstance(held, list):
                    held[:] = [
                        item
                        for item in held
                        if node_kind(item) != "VariableNode"
                        or str(item.vtype) != "event_t"
                        or item.value not in (None, "0")
                        or used[item.name] > 1
                    ]

    # One copy --------------------------------------------------------------------------------------------------
    def copied(self, call):
        """The loop that makes the copy ``call`` starts, or ``None``."""
        arguments = call.args or []
        if len(arguments) != _COPIES[call.name] or not all(
            map(_is_repeatable, arguments)
        ):
            return None
        index = "cgl_k"
        while index in self.names:
            index += "_"
        target, source, count = arguments[:3]
        to_index = from_index = index
        if call.name == "async_work_group_strided_copy":
            strided = _binary(index, "*", arguments[3])
            space = pointer_space(target, self.spaces)
            if space == "local":
                from_index = strided
            elif space == "global":
                to_index = strided
            else:
                return None
        self.count += 1
        return _replace(
            _parsed(_COPY.format(k=index)),
            {
                "cgl_count": count,
                "cgl_to": _element(target, to_index),
                "cgl_from": _element(source, from_index),
            },
        )


def _binary(left, op, right):
    made = _parsed("cgl_a = cgl_b + cgl_c;").right
    made.left, made.op, made.right = left, op, right
    return made


def _element(pointer, index):
    """``pointer[index]``, with the offset of ``p + n`` and ``&p[n]`` in the index."""
    if node_kind(pointer) == "UnaryOpNode" and pointer.op == "&":
        operand = pointer.operand
        if node_kind(operand) == "ArrayAccessNode":
            made = copy.deepcopy(operand)
            made.index = _binary(operand.index, "+", index)
            return made
    if node_kind(pointer) == "BinaryOpNode" and pointer.op == "+":
        return _element(pointer.left, _binary(pointer.right, "+", index))
    made = _parsed("cgl_a = cgl_b[cgl_c];").right
    made.array, made.index = copy.deepcopy(pointer), index
    return made
