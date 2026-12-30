"""Function templates that share their name with a function of another namespace.

The passes that instantiate templates know them by name. With ::

    float scale(float x) { return x * 2; }
    namespace lib { template <typename T> T scale(T x) { return x * 3; } }

the call ``scale(y)`` of a kernel would instantiate ``lib::scale``. :func:`distinct_function_homonyms` gives the
functions of each such namespace, except the global one, a name that occurs nowhere else in the unit, ``lib_scale``,
and renames the calls that C++ name lookup binds to them ([basic.lookup.qual], [basic.lookup.unqual],
[namespace.udir]). Every qualifier and namespace stays, as in struct_homonyms.py.

A name keeps its spelling where the calls can't be told apart by their text: it is declared in a structure, a block
or an unnamed namespace, it is an entry point's, which the host knows, it is used as a value, or the types of the
arguments may choose the namespace ([basic.lookup.argdep]). Functions that are no templates are told apart later
(namespaced_functions.py).
"""

from __future__ import annotations

import re

from .name_patterns import any_name
from .namespaced_functions import nominated_namespaces_in_scope
from .struct_homonyms import (
    _IDENT,
    _NOT_A_RETURN_TYPE,
    _STRUCT_DECLARATION,
    _USING_DIRECTIVE,
    _enclosing,
    _qualifier,
    _Scopes,
)
from .text_scanners import mask_comments_and_literals

__all__ = ["distinct_function_homonyms"]

_DECLARED = re.compile(
    rf"(?:\b(?P<word>{_IDENT})\s+|[>*&\]]\s*)(?P<name>\b{_IDENT})\s*(?=\()"
)
_ENTRY = re.compile(r"\b(?:kernel|vertex|fragment|mesh|object|visible|intersection)\b")
_NO_RETURN_TYPES = _NOT_A_RETURN_TYPE | {
    *("if", "while", "for", "switch", "sizeof", "alignof", "decltype", "operator"),
    *("and", "or", "not", "goto", "new", "delete", "using", "typedef", "alignas"),
}


def distinct_function_homonyms(code: str) -> str:
    """``code`` with the functions of a namespace renamed where a template shares its name with another namespace's."""
    if "namespace" not in code or "template" not in code:
        return code
    masked = mask_comments_and_literals(code)
    scopes = _Scopes(masked)
    homonyms = _homonyms(masked, scopes)
    if not homonyms:
        return code
    typed = {
        scopes.namespace_at(match.start())
        for match in _STRUCT_DECLARATION.finditer(masked)
    }
    directives = _directives(masked, scopes)
    uses: dict[str, list[tuple[int, str]]] = {name: [] for name in homonyms}
    for match in re.finditer(rf"\b(?:{any_name(sorted(homonyms))})\b", masked):
        name = match.group()
        if name not in uses:
            continue
        namespace = _bound_namespace(
            match, masked, scopes, homonyms[name], typed, directives
        )
        if namespace is None:
            del uses[name]
        elif namespace:
            uses[name].append((match.start(), namespace))
    taken = set(re.findall(_IDENT, masked))
    renamed: dict[tuple[str, str], str] = {}
    edits = []
    for name, found in sorted(uses.items()):
        for start, namespace in found:
            if (namespace, name) not in renamed:
                given = f"{namespace.replace('::', '_')}_{name}"
                while given in taken:
                    given += "_"
                taken.add(given)
                renamed[namespace, name] = given
            edits.append((start, start + len(name), renamed[namespace, name]))
    parts, position = [], 0
    for start, end, text in sorted(edits):
        parts += [code[position:start], text]
        position = end
    return "".join([*parts, code[position:]])


def _homonyms(masked: str, scopes: _Scopes) -> dict[str, set[str]]:
    """The names that a function template shares with a function of another namespace, and their namespaces."""
    declared: dict[str, set[str]] = {}
    templates: set[str] = set()
    unsafe: set[str] = set()
    for match in _DECLARED.finditer(masked):
        if match["word"] in _NO_RETURN_TYPES:
            continue
        name, start = match["name"], match.start("name")
        frame = scopes.innermost(start)
        if frame is not None and frame.namespace is None:
            if match["word"] or _has_body(masked, match.end()):
                unsafe.add(name)
            continue
        # What stands between the last declaration and the name.
        head = masked[_head_start(masked, start) : start]
        if "(" in head and head.count("(") != head.count(")"):
            continue  # A parameter of a function.
        if _ENTRY.search(head):
            unsafe.add(name)
        if re.search(r"\btemplate\s*<", head):
            templates.add(name)
        declared.setdefault(name, set()).add(scopes.namespace_at(start))
    return {
        name: declared[name]
        for name in templates - unsafe
        if len(declared[name]) > 1
        # The program adds overloads to the library's functions there.
        and not any(
            "<unnamed>" in namespace or namespace.split("::")[0] == "metal"
            for namespace in declared[name]
        )
    }


def _head_start(masked: str, position: int) -> int:
    return max(masked.rfind(character, 0, position) for character in ";{}") + 1


def _has_body(masked: str, opening: int) -> bool:
    """Whether the parameter list that opens at ``opening`` is followed by the body of a function."""
    depth = 0
    for match in re.compile(r"[()]").finditer(masked, opening):
        depth += 1 if match.group() == "(" else -1
        if not depth:
            behind = re.compile(r"(?:\s|\b\w+\b)*").match(masked, match.end())
            return masked[behind.end() : behind.end() + 1] == "{"
    return False


def _bound_namespace(
    match, masked, scopes, namespaces, typed, directives
) -> str | None:
    """The namespace whose function the name at ``match`` is, ``""`` for the global one and for something else.

    ``None`` says that the text doesn't tell.
    """
    name, start = match.group(), match.start()
    before = masked[:start].rstrip()[-2:]
    if before.endswith(".") or before == "->":
        return ""  # A member.
    behind = masked[match.end() : match.end() + 64].lstrip()[:1]
    qualifier, qualified = _qualifier(masked, start)
    if behind not in ("(", "<"):
        # Another variable may have the name; a function that is passed on by name is not followed.
        is_value = qualified or before[-1:] in ("&", "(", ",", "<")
        return None if is_value and behind in (",", ")", ">", ";") else ""
    origin = scopes.namespace_at(start)
    if qualified:
        if qualifier is None:
            return ""
        found = scopes.resolve(qualifier, origin) if qualifier != "::" else ""
        return found if found in namespaces else ""

    def nominated_by(namespace):
        return [
            target
            for at, owner, frame, target in directives
            if owner == namespace
            and at < start
            and (
                frame is None
                or frame.namespace is not None
                or frame.start <= start < frame.end
            )
        ]

    for scope in _enclosing(origin):
        found = {scope} | set(
            nominated_namespaces_in_scope(origin, scope, nominated_by)
        )
        found &= namespaces
        if len(found) > 1:
            return None
        if found:
            (namespace,) = found
            return None if (namespaces - {namespace}) & typed else namespace
    return None


def _directives(masked: str, scopes: _Scopes) -> list[tuple]:
    """The using-directives: position, namespace and block that they are in, and the namespace that they nominate."""
    found = []
    for match in _USING_DIRECTIVE.finditer(masked):
        origin = scopes.namespace_at(match.start())
        target = scopes.resolve(match["target"], origin)
        if target is not None:
            frame = scopes.innermost(match.start())
            found.append((match.start(), origin, frame, target))
    return found
