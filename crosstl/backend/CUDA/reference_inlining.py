"""Calls whose reference arguments no copy can stand for, written as the body of the function they call.

``swap(row[i], row[j])`` with ``template <typename T> void swap(T& a, T& b)`` writes two elements of memory that both
references can name. CrossGL passes a written reference in and out by copy, which loses a write when the elements are
one object, so :class:`~.reference_parameters.ReferenceParameters` refuses such a call. A reference is another name
for the object it binds (C++17 [dcl.ref]), and the call of a function that returns nothing does what its body does
with that name, so :func:`inline_reference_call` replaces the call statement by a copy of the body::

    uint32_t tmp = row[i]; row[i] = row[j]; row[j] = tmp;

The body keeps its meaning only when the argument names one object throughout: its indices are the caller's own
variables, which no reference argument of the call is, and it is not itself named by a reference. Other arguments become variables of their declared type, and
the callee's variables get names the caller does not use. A type parameter is the element type of the argument that
deduces it. A callee that returns a value, returns early, declares other storage or has overloads stays a call.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    FunctionCallNode,
    MemberAccessNode,
    ReturnNode,
    VariableNode,
)
from .function_templates import template_parameters
from .keyword_renames import source_identifier_names, unused_identifier_name
from .static_local_memory import _nodes, _texts

__all__ = ["inline_reference_call"]

_WORD = re.compile(r"\b[A-Za-z_]\w*")
_ARRAY_SUFFIX = re.compile(r"\[[^\[\]]*\]\s*$")
# The attributes of a statement that hold the statements it runs.
_BODIES = frozenset(
    {
        "body",
        "if_body",
        "else_body",
        "if_chain",
        "else_if_chain",
        "statements",
        "cases",
        "default",
        "default_case",
    }
)


class _Unsuitable(Exception):
    pass


def inline_reference_call(function, call, callee, references, local):
    """Replace the statement ``call`` in ``function`` by the body of ``callee``; returns whether it could.

    ``references`` holds the indices of the parameters of ``callee`` that it writes through, and ``local`` the names
    of ``function`` that only it can write.
    """
    try:
        body = _inlined_body(function, call, callee, references, local)
    except _Unsuitable:
        return False
    return _replace_statement(function, call, body)


def _name_and_type(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name") or ""), str(parameter.get("type") or "")
    return str(parameter.name or ""), str(parameter.vtype or "")


def _inlined_body(function, call, callee, references, local):
    returned = str(getattr(callee, "return_type", "") or "").split()
    body = copy.deepcopy(getattr(callee, "body", None))
    if not returned or returned[-1] != "void" or not isinstance(body, list):
        raise _Unsuitable
    if body and isinstance(body[-1], ReturnNode) and body[-1].value is None:
        body.pop()
    arguments = list(call.args or [])
    parameters = [_name_and_type(item) for item in callee.params or []]
    _check_places(function, arguments, references, local)
    types = _type_arguments(function, callee, call, parameters, arguments)
    taken = set(source_identifier_names(function)) | set(source_identifier_names(body))
    names, declared = {}, []
    for index, ((name, vtype), argument) in enumerate(zip(parameters, arguments)):
        if not name:
            continue
        if index in references:
            names[name] = argument
            continue
        if "&" in vtype and not _is_local_value(argument, local):
            raise _Unsuitable
        fresh = unused_identifier_name(name, taken)
        taken.add(fresh)
        names[name] = fresh
        plain = " ".join(vtype.replace("&", " ").split())
        declared.append(VariableNode(plain, fresh, argument, qualifiers=[]))
    for node in list(_nodes(body)):
        if isinstance(node, ReturnNode):
            raise _Unsuitable
        if not hasattr(node, "vtype"):
            continue
        if type(node) is not VariableNode or getattr(node, "qualifiers", None):
            raise _Unsuitable
        if node.name in names:
            raise _Unsuitable
        fresh = unused_identifier_name(node.name, taken)
        taken.add(fresh)
        names[node.name] = node.name = fresh
    _substitute(body, names)
    statements = [*declared, *body]
    _substitute_types(statements, types)
    return statements


def _check_places(function, arguments, references, local):
    """Refuse a reference argument whose object the callee's own writes could change."""
    roots = {_root(arguments[index]) for index in references}
    if any(
        item.name in roots and "&" in str(item.vtype)
        for item in _nodes(function.body)
        if hasattr(item, "vtype") and hasattr(item, "name")
    ):
        raise _Unsuitable
    for index in references:
        node = arguments[index]
        while not isinstance(node, str):
            if isinstance(node, MemberAccessNode):
                node = node.object
            elif isinstance(node, ArrayAccessNode):
                for part in _nodes([node.index]):
                    if not isinstance(part, (list, BinaryOpNode)):
                        raise _Unsuitable
                for _owner, _key, text in _texts([node.index]):
                    if not _WORD.fullmatch(text):
                        continue
                    if text not in local or text in roots:
                        raise _Unsuitable
                node = node.array
            else:
                raise _Unsuitable


def _root(node):
    while not isinstance(node, str):
        if isinstance(node, MemberAccessNode):
            node = node.object
        elif isinstance(node, ArrayAccessNode):
            node = node.array
        else:
            raise _Unsuitable
    return node.strip()


def _is_local_value(argument, local):
    """Whether ``argument`` is a number or a variable that only the caller can write."""
    return isinstance(argument, str) and (
        argument in local or _WORD.fullmatch(argument) is None
    )


def _type_arguments(function, callee, call, parameters, arguments):
    """The type parameters of ``callee`` and the caller's spelling of what each stands for in ``call``."""
    template = template_parameters(callee) or []
    if not template:
        return {}
    if "<" in str(call.name) or any(
        item.pack or not item.is_type or not item.name for item in template
    ):
        raise _Unsuitable
    names = {item.name for item in template}
    found = {}
    for (_name, vtype), argument in zip(parameters, arguments):
        words = [
            word for word in _WORD.findall(vtype) if word not in ("const", "volatile")
        ]
        if len(words) == 1 and words[0] in names and "*" not in vtype:
            given = _place_type(function, argument)
            if found.setdefault(words[0], given) != given:
                raise _Unsuitable
    if found.keys() != names or None in found.values():
        raise _Unsuitable
    return found


def _place_type(function, argument):
    """The declared type of the object ``argument`` names, or ``None``."""
    depth, node = 0, argument
    while isinstance(node, ArrayAccessNode):
        depth, node = depth + 1, node.array
    if not isinstance(node, str):
        return None
    declared = [
        vtype
        for name, vtype in [
            *map(_name_and_type, function.params or []),
            *(
                (str(item.name), str(item.vtype or ""))
                for item in _nodes(function.body)
                if hasattr(item, "vtype")
            ),
        ]
        if name == node
    ]
    if len(declared) != 1:
        return None
    text = declared[0].replace("__restrict__", " ").replace("__restrict", " ").strip()
    text = text.removesuffix("&").strip()
    for _level in range(depth):
        if text.endswith("*"):
            text = text[:-1].strip()
        elif _ARRAY_SUFFIX.search(text):
            text = _ARRAY_SUFFIX.sub("", text).strip()
        else:
            return None
    words = [word for word in text.split() if word not in ("const", "volatile")]
    text = " ".join(words)
    return text if text and text != "auto" and not re.search(r"[*&\[]", text) else None


def _substitute(body, names):
    for node in _nodes(body):
        if isinstance(node, FunctionCallNode) and str(node.name) in names:
            raise _Unsuitable
    for owner, key, text in list(_texts(body)):
        if "Builtin" in type(owner).__name__:
            # ``threadIdx.x`` keeps its component as text.
            continue
        if text in names:
            value = names[text]
            value = value if isinstance(value, str) else copy.deepcopy(value)
            if isinstance(owner, list):
                owner[key] = value
            else:
                setattr(owner, key, value)
        elif not text.startswith('"') and names.keys() & set(_WORD.findall(text)):
            raise _Unsuitable


def _substitute_types(statements, types):
    if not types:
        return
    pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, types))})\b")
    for node in _nodes(statements):
        if isinstance(node, list):
            continue
        for field in ("vtype", "target_type"):
            text = getattr(node, field, None)
            if isinstance(text, str):
                setattr(node, field, pattern.sub(lambda m: types[m[0]], text))
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            node.name = pattern.sub(lambda m: types[m[0]], node.name)


def _replace_statement(function, call, body):
    """Put the statements ``body`` where ``call`` is a statement of ``function``; returns whether it is one."""
    replaced = False

    def bodies(value):
        nonlocal replaced
        if value is call:
            replaced = True
            return list(body)
        if isinstance(value, list):
            result = []
            for item in value:
                if item is call:
                    replaced = True
                    result.extend(body)
                else:
                    result.append(bodies(item))
            value[:] = result
            return value
        if isinstance(value, tuple):
            return tuple(bodies(item) for item in value)
        for field in _BODIES & set(getattr(value, "__dict__", ())):
            setattr(value, field, bodies(getattr(value, field)))
        return value

    if any(
        node is not call and any(item is call for item in _operands(node))
        for node in _nodes(function.body)
        if not isinstance(node, list)
    ):
        return False
    function.body = bodies(function.body)
    return replaced


def _operands(node):
    """What the fields of ``node`` that are not bodies hold, lists of operands included."""
    for field, value in vars(node).items():
        if field in _BODIES:
            continue
        if isinstance(value, (list, tuple)):
            yield from value
        else:
            yield value
