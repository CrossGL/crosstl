"""The type traits of ``<type_traits>`` in the instances of CUDA and HIP templates.

A template asks ``std::is_same_v<T, float>`` about its parameter, returns ``std::conditional_t<C, A, B>``, or takes
part in a call only where ``std::enable_if_t<std::is_integral<T>::value, T>`` names a type ([temp.deduct]p8). In a
copy of the template for one ``T`` each of these has a value: :func:`fold_traits` writes it in place of the trait, and
:func:`keep_chosen_branches` drops the branches of ``if constexpr`` that the copy discards ([stmt.if]p2).

It also drops a branch that is never taken and would stop the program, ``if (columns > most) { abort(); }``: no target
has a word for that.
"""

from __future__ import annotations

import re
from dataclasses import replace

from ..common_ast import FunctionCallNode, IfNode, VariableNode
from .array_extents import fold_integer_constant
from .function_templates import _split_top_level
from .record_types import walk
from .type_spellings import type_spelling

__all__ = [
    "TRAITS",
    "fold_traits",
    "has_constexpr_branches",
    "has_types",
    "keep_chosen_branches",
    "names_traits",
    "stopping_functions",
]

# Whether each integer type has a sign, by the name that the importer compares types with.
_INTEGERS = {
    "bool": False,
    "char": True,
    **{f"int{bits}_t": True for bits in (8, 16, 32, 64)},
    **{f"uint{bits}_t": False for bits in (8, 16, 32, 64)},
    "long long": True,
    "unsigned long long": False,
}
_FLOATS = frozenset({"float", "double", "long double"})
_QUALIFIED = r"(?:::)?(?:cuda::|hip::|thrust::)?(?:std::|thrust::)"
_NAMES = (
    *("is_same", "is_integral", "is_floating_point", "is_arithmetic", "is_signed"),
    *("is_unsigned", "is_pointer", "is_const", "is_void", "enable_if", "conditional"),
    *("remove_cv", "remove_const", "remove_volatile", "remove_reference"),
    *("remove_cvref", "remove_pointer", "decay", "make_unsigned", "make_signed"),
    *("type_identity", "common_type"),
)
# The words of a program that asks a trait.
TRAITS = frozenset(name + ending for name in _NAMES for ending in ("", "_v", "_t"))
_TRAIT = re.compile(rf"{_QUALIFIED}(?P<name>{'|'.join(_NAMES)})(?P<short>_v|_t)?\s*<")
_MEMBER = re.compile(r"\s*(?:::\s*(?:value|type)\b(?:\s*\(\s*\))?|\{\s*\}|\(\s*\))")
# What stands for a type that could not be told.
_UNKNOWN = re.compile(r"\b(?:auto|decltype)\b")
_TYPENAME = re.compile(r"\btypename\s+$")
_STOPS = frozenset({"__trap", "abort", "exit", "std::abort", "std::exit"})


class _NotViable(Exception):
    """An ``enable_if`` without a type: the template takes no part in the call."""


def _texts(node):
    for item in walk(node):
        for value in vars(item).values():
            for text in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(text, str):
                    yield text


def names_traits(function, parameters):
    """Whether ``function``, or a default in ``parameters``, asks a trait about a type."""
    texts = [str(item.default) for item in parameters if item.default is not None]
    texts += [str(item.kind) for item in parameters]
    return any(_TRAIT.search(text) for text in (*texts, *_texts(function)))


def _closing(text, start):
    """The index behind the ``>`` that closes the list that begins at ``start``, or ``None``."""
    depth = angle = 0
    for index in range(start, len(text)):
        character = text[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif depth == 0 and character == "<":
            angle += 1
        elif depth == 0 and character == ">":
            if angle == 0:
                return index + 1
            angle -= 1
    return None


def _without(text, words):
    return " ".join(word for word in text.split() if word not in words)


class _Folder:
    def __init__(self, canonical, constants, resolve=None):
        self.canonical = canonical
        self.constants = constants
        self.resolve = resolve

    def text(self, text):
        position = 0
        while True:
            match = _TRAIT.search(text, position)
            if match is None:
                return text
            end = _closing(text, match.end())
            if end is None:
                return text
            arguments = [
                self.text(item.strip())
                for item in _split_top_level(text[match.end() : end - 1])
            ]
            value = self.value(match["name"], arguments)
            if value is None:
                position = match.end()
                continue
            start = match.start()
            if match["short"] is None:
                member = _MEMBER.match(text, end)
                end = end if member is None else member.end()
            typename = _TYPENAME.search(text, 0, start)
            if typename is not None:
                start = typename.start()
            text = f"{text[:start]}{value}{text[end:]}"
            position = start + len(value)

    def condition(self, text):
        folded = fold_integer_constant(text, self.constants)
        return None if folded is None else bool(folded[0])

    def value(self, name, arguments):
        if name in ("enable_if", "conditional"):
            chosen = self.condition(arguments[0])
            if chosen is None:
                return None
            if name == "conditional":
                return arguments[1 if chosen else 2] if len(arguments) == 3 else None
            if not chosen:
                raise _NotViable
            return arguments[1] if len(arguments) > 1 else "void"
        spelled = [type_spelling(item, self.resolve) for item in arguments]
        if None in spelled or any(
            _UNKNOWN.search(item.name) or "decltype" in text
            for item, text in zip(spelled, arguments)
        ):
            return None  # the type itself is not known
        if name == "common_type":
            kinds = {str(self.compared(item.decayed())) for item in spelled}
            return str(spelled[0].decayed()) if len(kinds) == 1 else None
        if name == "is_same":
            if len(spelled) != 2:
                return None
            left, right = map(self.compared, spelled)
            return "true" if left == right else "false"
        given = spelled[0]
        plain = self.compared(given).name
        if re.search(r"::|<", plain):
            return None  # the type itself is not known
        whole = not (given.pointers or given.reference or given.extents)
        signed = _INTEGERS.get(plain) if whole else None
        real = whole and plain in _FLOATS
        answers = {
            "is_integral": signed is not None,
            "is_floating_point": real,
            "is_arithmetic": signed is not None or real,
            "is_signed": bool(signed) or real,
            "is_unsigned": signed is False,
            "is_pointer": given.is_pointer,
            "is_const": not given.reference and "const" in given.outer,
            "is_void": whole and plain == "void",
        }
        if name in answers:
            return "true" if answers[name] else "false"
        if name in ("make_unsigned", "make_signed"):
            if signed is None or plain == "bool":
                return None
            if plain.endswith("long long"):
                sign = "unsigned " if name == "make_unsigned" else ""
                return str(replace(given, name=f"{sign}long long"))
            bits = {"char": "8"}.get(plain) or re.search(r"\d+", plain)[0]
            sign = "u" if name == "make_unsigned" else ""
            return str(replace(given, name=f"{sign}int{bits}_t"))
        if name in ("remove_reference", "remove_cvref"):
            given = given.plain()
        if name in ("remove_const", "remove_volatile", "remove_cv", "remove_cvref"):
            dropped = {
                "remove_const": {"const"},
                "remove_volatile": {"volatile"},
            }.get(name, given.outer)
            # The qualifiers behind a reference belong to another type.
            if not given.reference:
                given = given.with_outer(given.outer - dropped)
        elif name == "remove_pointer" and given.is_pointer:
            given = given.pointee()
        elif name == "decay":
            given = given.decayed()
        return str(given)

    def compared(self, spelling):
        """``spelling`` with the one name that its type is compared by."""
        return replace(spelling, name=self.canonical(spelling.name))


def has_types(texts, canonical, constants) -> bool:
    """Whether every ``std::enable_if`` in ``texts`` has a type."""
    folder = _Folder(canonical, constants)
    try:
        for text in texts:
            folder.text(text)
    except _NotViable:
        return False
    return True


def fold_traits(value, canonical, constants, resolve=None):
    """``value``, a text or a node, with each trait whose answer is known replaced.

    ``resolve(name)`` gives the type that an alias stands for in the place of ``value``.
    """
    folder = _Folder(canonical, constants, resolve)

    def folded(text):
        try:
            return folder.text(text)
        except _NotViable:
            return text  # an ``enable_if`` without a type, which the generator names in its refusal

    if isinstance(value, str):
        return folded(value)
    for item in walk(value):
        for field, content in vars(item).items():
            if isinstance(content, str) and "std::" in content:
                setattr(item, field, folded(content))
            elif isinstance(content, list):
                content[:] = [
                    folded(text) if isinstance(text, str) else text for text in content
                ]
            elif isinstance(content, dict):
                for key, text in content.items():
                    if isinstance(text, str):
                        content[key] = folded(text)
    for item in walk(value):
        for field, content in vars(item).items():
            if isinstance(content, list):
                content[:] = map(_answer, content)
            else:
                setattr(item, field, _answer(content))
    return value


def _answer(node):
    """The value of a trait object that is called or built, ``std::is_signed<T>{}``, after its name was folded."""
    if (
        isinstance(node, FunctionCallNode)
        and node.name in ("true", "false")
        and not node.args
    ):
        return node.name
    return node


def _statements(body):
    if body is None:
        return []
    return body if isinstance(body, list) else [body]


def _chosen(node, constants):
    """The statements of the branch that the ``if constexpr`` ``node`` keeps, or ``None`` when that is not known."""
    chain = [*(node.if_chain or []), *(node.else_if_chain or [])]
    for condition, body in chain or [(node.condition, node.if_body)]:
        folded = fold_integer_constant(condition, constants)
        if folded is None:
            return None
        if folded[0]:
            return _statements(body)
    return _statements(node.else_body)


def _is_constexpr(node):
    return isinstance(node, IfNode) and (
        getattr(node, "is_constexpr", False) or any(node.if_constexpr)
    )


def has_constexpr_branches(function):
    """Whether ``function`` has an ``if constexpr``."""
    return any(map(_is_constexpr, walk(function)))


def stopping_functions(functions):
    """The names of the ``functions`` that always end the program, and of the library's."""
    names = set(_STOPS)
    found = True
    while found:
        found = {
            function.name
            for function in functions
            if function.name not in names and _calls_one(function.body, names)
        }
        names |= found
    return names


def _calls_one(statements, names):
    """Whether one of ``statements`` itself, not of a branch in them, is a call of a function in ``names``."""
    return any(
        isinstance(item, FunctionCallNode) and item.name in names
        for item in _statements(statements)
    )


def _may_stop(node, stops):
    """Whether a branch of ``node`` ends the program."""
    return isinstance(node, IfNode) and any(
        isinstance(item, FunctionCallNode) and item.name in stops for item in walk(node)
    )


def keep_chosen_branches(function, constants, stops=frozenset()):
    """Write the branch that each ``if constexpr`` of ``function`` keeps in its place.

    Any other ``if`` with a known condition counts as well when one of its branches calls a function in ``stops``.
    """
    changed = True
    while changed:
        changed = False
        for item in list(walk(function)):
            for field, content in vars(item).items():
                if not isinstance(content, list):
                    if _is_constexpr(content) or _may_stop(content, stops):
                        kept = _chosen(content, constants)
                        if kept is not None:
                            setattr(item, field, kept)
                            changed = True
                    continue
                for index, node in enumerate(content):
                    if not (_is_constexpr(node) or _may_stop(node, stops)):
                        continue
                    kept = _chosen(node, constants)
                    if kept is None:
                        continue
                    last = index == len(content) - 1
                    if last or not any(isinstance(i, VariableNode) for i in kept):
                        content[index : index + 1] = kept
                    else:
                        # The names it declares stay in a scope of their own.
                        content[index] = IfNode("true", kept)
                    changed = True
                    break
