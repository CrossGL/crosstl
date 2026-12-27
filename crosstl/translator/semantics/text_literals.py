"""Character literals as numbers, and texts passed to helpers as constant arrays.

``'a'`` is the number 97. GLSL, SPIR-V and WGSL have no character literals, and the generators of other targets wrote
the text ``"a"``. :func:`write_character_literals` writes the number, as an ``int8`` where the program may choose an
overload or a type by it.

A C-like helper may take a text, as in ``copy(message, "out of range")`` with a parameter of type ``constant char*``.
Only Metal, CUDA, HIP and OpenCL C have such values. For the other targets the text becomes a constant array of the
module, with the zero that ends it, and the call passes the array.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from .compute_entry_values import _global_names, _unique
from .hub_types import call_name, iter_functions
from .memory_places import pointee_type
from .narrow import narrow_of
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = ["character_code", "write_character_literals", "write_text_arguments"]

_HAS_TEXTS = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "opencl"})
_ESCAPE = re.compile(r"\\(?:[xX]([0-9a-fA-F]+)|([0-7]{1,3})|(.))", re.DOTALL)
_NAMED = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13}


def _bytes(text):
    """The bytes of the characters ``text`` spells between its quotes, in UTF-8."""
    codes, position = [], 0
    while position < len(text):
        escape = _ESCAPE.match(text, position)
        if escape is None:
            codes.extend(text[position].encode())
            position += 1
            continue
        position = escape.end()
        digits, octal, named = escape.groups()
        if digits or octal:
            codes.append((int(digits, 16) if digits else int(octal, 8)) & 255)
        else:
            codes.extend([_NAMED[named]] if named in _NAMED else named.encode())
    return codes


def _signed(code):
    return code - 256 if code > 127 else code


def character_code(text):
    """The value of the character literal ``'text'``, a signed 8-bit number, or ``None`` for several characters."""
    codes = _bytes(text)
    return _signed(codes[0]) if len(codes) == 1 else None


def _is_text(node, type_name):
    return (
        isinstance(node, A.LiteralNode)
        and isinstance(node.value, str)
        and getattr(node.literal_type, "name", None) == type_name
    )


def _integer(value, source_location=None):
    literal = A.LiteralNode(
        abs(value), A.PrimitiveType("int"), source_location=source_location
    )
    return A.UnaryOpNode("-", literal) if value < 0 else literal


def _literals(program, type_name):
    """``(parent, field, key, literal)`` of the literals of ``program`` that ``type_name`` types."""
    found, seen, pending = [], set(), [program]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if _is_text(child, type_name):
                found.append((node, field, key, child))
            else:
                pending.append(child)
    return found


def write_character_literals(program, target) -> None:
    """Write each character literal of ``program`` as its number."""
    if target in {"cgl", "crossgl"}:
        return
    for parent, field, key, literal in _literals(program, "char"):
        code = character_code(literal.value)
        if code is None:
            continue
        number = _integer(code, getattr(literal, "source_location", None))
        # An overload, ``sizeof`` or the type of an ``auto`` variable depends on the literal's type.
        chooses = isinstance(parent, A.FunctionCallNode) or (
            isinstance(parent, A.VariableNode)
            and getattr(parent.var_type, "name", None) in {None, "auto", "let"}
        )
        set_child(parent, field, key, call("int8", [number]) if chooses else number)


def _takes_text(declared):
    pointee = getattr(declared, "pointee_type", None)
    narrow = pointee is not None and narrow_of(pointee)
    return bool(narrow) and narrow.bits == 8 and narrow.lanes == 1


def write_text_arguments(program, target) -> None:
    """Pass the texts that ``program`` gives to ``constant char*`` parameters and variables as constant arrays."""
    if target in _HAS_TEXTS:
        return
    literals = _literals(program, "string")
    if not literals:
        return
    parameters = {}
    for function in iter_functions(program):
        parameters.setdefault(function.name, []).append(function.parameters)
    used = set(_global_names(program))
    arrays = {}
    for parent, field, key, literal in literals:
        if isinstance(parent, A.FunctionCallNode) and field in {"arguments", "args"}:
            taken = [
                pointee_type(listed[key], "param_type") is not None
                and _takes_text(listed[key].param_type)
                for listed in parameters.get(call_name(parent), [])
                if len(listed) > key
            ]
            if not any(taken):
                continue
        elif not (isinstance(parent, A.VariableNode) and _takes_text(parent.var_type)):
            continue
        name = arrays.get(literal.value)
        if name is None:
            name = arrays[literal.value] = _unique("cgl_text", used)
            codes = [*map(_signed, _bytes(literal.value)), 0]
            program.global_variables.append(
                A.VariableNode(
                    name,
                    A.ArrayType(
                        A.NamedType("int8"),
                        A.LiteralNode(len(codes), A.PrimitiveType("int")),
                    ),
                    A.ArrayLiteralNode([_integer(code) for code in codes]),
                    qualifiers=["constant"],
                )
            )
        identifier = A.IdentifierNode(
            name, source_location=copy.copy(getattr(literal, "source_location", None))
        )
        set_child(parent, field, key, identifier)
