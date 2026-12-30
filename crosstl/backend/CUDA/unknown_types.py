"""The refusal of ``decltype`` where the type of its expression could not be told, in CUDA and HIP programs.

:mod:`.deduced_types` names the types that it knows. What is left has no form in CrossGL: a variable would take the
type of its initializer, and ``std::is_same<decltype(c ? p : q), T>::value`` would become the name of a constant that
nobody declares. So the import is refused where code for the device has such a type, in a declaration, a cast, a trait,
a template argument or ``sizeof``, or where it names an alias of one. Code that only the host runs stays as it is.
"""

from __future__ import annotations

import re

from ..common_ast import (
    FunctionCallNode,
    FunctionNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .function_templates import template_parameters

__all__ = ["names_unknown_type", "refuse_unknown_types"]

_LISTS = ("functions", "kernels", "statements", "structs", "global_variables")
_DEVICE_QUALIFIERS = frozenset({"__device__", "__global__"})
# A type that is not known, and the ``auto`` that a pass has written for one in a list of template arguments.
_UNKNOWN = re.compile(r"\bdecltype\s*\((?!\s*auto\s*\))|<[^()]*\bauto\b")
_WORD = re.compile(r"[A-Za-z_]\w*")
_NAME = re.compile(r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
# The fields of nodes, and the keys of a HIP parameter, whose text is a type.
_TYPES = frozenset({"vtype", "target_type", "return_type", "type"})
_SIZES = frozenset({"sizeof", "alignof"})


def _texts(tree):
    """``(node, field, text)`` for each text in ``tree`` that is no literal."""
    pending, seen = [(None, "", tree)], set()
    while pending:
        node, field, value = pending.pop()
        if isinstance(value, str):
            if value[:1] not in ('"', "'"):
                yield node, field, value
        elif isinstance(value, (list, tuple)):
            pending.extend((node, field, item) for item in reversed(value))
        elif isinstance(value, dict):
            pending.extend((node, key, item) for key, item in value.items())
        elif hasattr(value, "__dict__") and id(value) not in seen:
            seen.add(id(value))
            fields = reversed(vars(value).items())
            pending.extend((value, name, item) for name, item in fields)


def _is_unknown(node, field, text):
    if field == "name" and isinstance(node, FunctionCallNode) and text == "decltype":
        return True
    return _UNKNOWN.search(text) is not None


def names_unknown_type(function):
    """Whether a text in the body of ``function`` has a ``decltype``."""
    return any(_is_unknown(*item) for item in _texts(function.body))


class _Item:
    """A function, a structure without its functions, or a variable of the program."""

    def __init__(self, node, parts, owner=None):
        self.node, self.owner = node, owner
        self.name = str(node.name).rpartition("::")[2].strip()
        self.texts = list(_texts(parts))

    def words(self):
        return {word for _, _, text in self.texts for word in _WORD.findall(text)}


def _items(program):
    for attribute in _LISTS:
        for node in getattr(program, attribute, None) or []:
            if template_parameters(node):
                continue
            if isinstance(node, FunctionNode):
                yield _Item(node, _parts(node))
            elif isinstance(node, VariableNode):
                yield _Item(node, node)
            elif isinstance(node, StructNode):
                members = [
                    item
                    for field in ("members", "methods", "static_methods")
                    for item in getattr(node, field, None) or []
                ]
                functions = {
                    id(item): item for item in members if isinstance(item, FunctionNode)
                }
                yield _Item(node, [i for i in members if id(i) not in functions])
                for item in functions.values():
                    if not template_parameters(item):
                        yield _Item(item, _parts(item), str(node.name))


def _parts(function):
    return [{"return_type": function.return_type}, function.params, function.body]


def _reached(items):
    """Those of ``items`` that code for the device has or names; all of them in a program without such code."""

    def on_device(item):
        qualifiers = {
            str(word) for word in getattr(item.node, "qualifiers", None) or ()
        }
        return type(item.node).__name__ == "KernelNode" or bool(
            _DEVICE_QUALIFIERS & qualifiers
        )

    pending = [
        item
        for item in items
        if isinstance(item.node, FunctionNode) and on_device(item)
    ]
    if not pending:
        return items
    by_name = {}
    for item in items:
        name = "operator" if item.name.startswith("operator") else item.name
        by_name.setdefault(name, []).append(item)
    reached = {id(item) for item in pending}
    seen = {"operator"}
    pending += [item for item in by_name.get("operator", ()) if id(item) not in reached]
    while pending:
        item = pending.pop()
        reached.add(id(item))
        for word in item.words() - seen:
            seen.add(word)
            pending += [i for i in by_name.get(word, ()) if id(i) not in reached]
    return [item for item in items if id(item) in reached]


def _unknown_aliases(program):
    """The names of the aliases in ``program`` that stand for an unknown type, some of them for a known one elsewhere."""
    aliases = {}
    for node, field, text in _texts(program):
        if field == "alias_type" and isinstance(node, TypeAliasNode):
            aliases.setdefault(str(node.name), []).append(text)
    unknown = {
        name for name, texts in aliases.items() if any(map(_UNKNOWN.search, texts))
    }
    while unknown:
        more = {
            name
            for name, texts in aliases.items()
            if name not in unknown
            and any(word in unknown for text in texts for word in _WORD.findall(text))
        }
        if not more:
            break
        unknown |= more
    return unknown


def _named_alias(node, field, text, function, types, unknown):
    """The alias of an unknown type that ``text`` names as a type, or ``None``."""
    if not (
        field in _TYPES
        or "<" in text
        or isinstance(node, FunctionCallNode)
        and (field == "name" or node.name in _SIZES)
    ):
        return None
    for match in _NAME.finditer(text):
        name = re.sub(r"\s+", "", match[0])
        if name.rpartition("::")[2] not in unknown:
            continue
        types.place = node
        if types.declared_type(name, function) is not None:
            continue
        stands_for = types.named_in(function)(name)
        if stands_for == "auto" or "decltype" in stands_for:
            return name
    return None


def refuse_unknown_types(program, types, refuse):
    """Call ``refuse`` for each type in the device code of ``program`` that could not be told, outside of templates.

    ``types`` is a ``TypeReader`` of ``program``.
    """
    unknown = _unknown_aliases(program)
    items = list(_items(program))
    if not unknown and not any(_is_unknown(*text) for i in items for text in i.texts):
        return
    reached = {id(item) for item in _reached(items)}
    reasons = {}
    for item in items:
        function = item.node
        if not isinstance(function, FunctionNode):
            function = FunctionNode("void", "", [], [])
        if item.owner is not None:
            types.owners[id(function)] = (function, item.owner)
        for node, field, text in item.texts:
            if field == "alias_type":
                continue
            if id(item) not in reached and not (
                # The initializer of a variable is written for every target.
                isinstance(item.node, VariableNode) and field != "vtype"
            ):
                continue
            if _is_unknown(node, field, text):
                subject = "decltype(...)" if text == "decltype" else text
            else:
                subject = unknown and _named_alias(
                    node, field, text, function, types, unknown
                )
            if subject:
                named = field == "vtype" and isinstance(node, VariableNode)
                subject = f"{text} {node.name}" if named else subject
                reasons[f"'{subject}': the type of the expression cannot be told"] = (
                    None
                )
    types.place = None
    for reason in reasons:
        refuse(reason)
