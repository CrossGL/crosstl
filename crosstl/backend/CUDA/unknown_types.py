"""The refusal of ``decltype`` where the type of its expression could not be told, in CUDA and HIP programs.

:mod:`.deduced_types` names the types that it knows. What is left has no form in CrossGL: a variable would take the
type of its initializer, and ``std::is_same<decltype(c ? p : q), T>::value`` would become the name of a constant that
nobody declares. So the import is refused where code for the device has such a type, in a declaration, a cast, a trait,
a template argument or ``sizeof``, or where it names an alias of one. A function that only the host can run is marked
as one (:mod:`.host_functions`), so no target gets a type that nobody could tell, and a structure that only the host has
goes without such a member.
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
from .device_uses import (
    TYPE_FIELDS,
    device_parts,
    program_items,
    used_on_device,
    without_device_qualifiers,
)

__all__ = ["names_deduced_types", "refuse_unknown_types"]

# A type that is not known, and the ``auto`` that a pass has written for one in a list of template arguments.
_UNKNOWN = re.compile(r"\bdecltype\s*\((?!\s*auto\s*\))|<[^()]*\bauto\b")
_WORD = re.compile(r"[A-Za-z_]\w*")
_NAME = re.compile(r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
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
        field in TYPE_FIELDS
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


def names_deduced_types(function):
    """Whether the types in ``function`` depend on an expression, so that a copy for each argument has to tell them."""
    returned = str(function.return_type)
    return (
        "auto" in returned.split()
        or "decltype" in returned
        or names_unknown_type(function)
    )


def refuse_unknown_types(program, types, refuse):
    """Call ``refuse`` for each type in the device code of ``program`` that could not be told, outside of templates.

    ``types`` is a ``TypeReader`` of ``program``. The result tells whether other functions with such a type are marked
    as functions of the host now.
    """
    unknown = _unknown_aliases(program)
    items = [
        (node, list(_texts(device_parts(node)))) for node in program_items(program)
    ]
    if not unknown and not any(
        _is_unknown(*text) for _, texts in items for text in texts
    ):
        return False
    used = used_on_device(program, types)
    has_device_code = any(isinstance(node, FunctionNode) for node in used.values())
    marked = False
    reasons = {}
    for item, texts in items:
        function = item
        if not isinstance(item, FunctionNode):
            function = FunctionNode("void", "", [], [])
        elif getattr(item, "member_of", None) is not None:
            types.owners[id(item)] = (item, item.member_of)
        is_used, subjects = id(item) in used, []
        for node, field, text in texts:
            if field == "alias_type":
                continue
            if _is_unknown(node, field, text):
                subject = "decltype(...)" if text == "decltype" else text
            else:
                subject = unknown and _named_alias(
                    node, field, text, function, types, unknown
                )
            if subject:
                named = field == "vtype" and isinstance(node, VariableNode)
                subjects.append(f"{text} {node.name}" if named else subject)
                # The initializer of a variable is written for every target.
                if is_used or isinstance(item, VariableNode) and field != "vtype":
                    reasons[
                        f"'{subjects[-1]}': the type of the expression cannot be told"
                    ] = None
        if is_used or not subjects or not has_device_code:
            continue
        if isinstance(item, StructNode):
            item.members = [
                member
                for member in item.members or []
                if not _is_unknown(member, "vtype", str(getattr(member, "vtype", "")))
            ]
        elif isinstance(item, FunctionNode):
            item.runs_on_host = marked = True
            # A member function can have the qualifier of a device without a use on one.
            item.qualifiers = without_device_qualifiers(item)
    types.place = None
    for reason in reasons:
        refuse(reason)
    return marked
