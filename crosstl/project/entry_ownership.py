"""Which entry points of a generated artifact use each reflected resource and constant.

A file with several kernels declares the resources and the specialization constants of all of them at module scope.
The host creates one pipeline per entry point and must supply what that entry point uses, so a reflected record names
its users in ``metadata.entryPoints``. :func:`source_users` follows the names that every entry point of an HLSL, GLSL
or Metal file reaches through the functions, structures, macros and initializers it refers to, and
:func:`spirv_users` the ids of a SPIR-V module.

A name counts as used where any declaration of that name is within reach, so a local variable that hides a constant
makes the constant count as used. A file that cannot be divided into declarations gives no owners at all.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = ["source_users", "spirv_users", "with_entry_points"]

_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[A-Za-z_]\w*|[(){}\[\];,=:]')
_NAME = re.compile(r"[A-Za-z_]\w*")
_DEFINE = re.compile(r"\s*#\s*define\s+([A-Za-z_]\w*)(.*)", re.S)
_RECORDS = frozenset({"struct", "class", "union", "enum"})
_BLOCKS = frozenset({"cbuffer", "tbuffer", "uniform", "buffer", "in", "out"})
# Names before a parenthesis that belong to a declaration without being the function it declares.
_ATTRIBUTES = frozenset({"layout", "register", "packoffset", "alignas", "decltype"})
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_ID = re.compile(r"%[\w.$]+")
_INSTRUCTION = re.compile(r"\s*(?:(%[\w.$]+)\s*=\s*)?(Op\w+)\s*(.*)")


def _names(text):
    return set(_NAME.findall(text))


def _without_directives(source):
    """``source`` without its preprocessor lines, and the names that each macro stands for."""
    macros: dict[str, set[str]] = {}
    lines = []
    for line in source.replace("\\\n", " ").split("\n"):
        if not line.lstrip().startswith("#"):
            lines.append(line)
        elif match := _DEFINE.match(line):
            macros.setdefault(match.group(1), set()).update(_names(match.group(2)))
    return "\n".join(lines), macros


def _declarations(source):
    """The text of each module-scope declaration of ``source`` with its outermost tokens, or ``None``.

    A token is outermost outside every bracket; a bracketed part stands for itself as its opening bracket.
    """
    found: list[tuple[str, list[str]]] = []
    outer: list[str] = []
    waiting: list[str] = []
    start = 0
    for match in _TOKEN.finditer(source):
        token = match.group()
        if token in _CLOSING:
            if not waiting:
                outer.append(token)
            waiting.append(_CLOSING[token])
            continue
        if token in ")]}":
            if not waiting or waiting.pop() != token:
                return None
            if waiting or token != "}" or not _is_function(outer):
                continue
        elif waiting:
            continue
        elif token != ";":
            outer.append(token)
            continue
        found.append((source[start : match.end()], outer))
        outer, start = [], match.end()
    return None if waiting else found


def _function_name(outer):
    """The function that the outermost tokens of a declaration declare, or ``None``."""
    for name, bracket in zip(outer, outer[1:]):
        if name == "=":
            return None
        if bracket == "(" and _NAME.fullmatch(name) and name not in _ATTRIBUTES:
            return name
    return None


def _is_function(outer):
    """Whether the braces that end ``outer`` are the body of a function."""
    return _function_name(outer) is not None and not _RECORDS & set(outer[:1])


def _declared(text, outer):
    """The names that a declaration declares."""
    words = [token for token in outer if _NAME.fullmatch(token)]
    if _is_function(outer):
        return {_function_name(outer)}
    if _RECORDS & set(words):
        # Its variables, and its base types, count as names of the record.
        return set(words[min(words.index(word) for word in _RECORDS & set(words)) :])
    names = set()
    if "{" in outer and "=" not in outer and _BLOCKS & set(words):
        # The members of a block without an instance name are names of the module.
        names.add(outer[outer.index("{") - 1])
        body = text[text.index("{") + 1 : text.rindex("}")]
        for member, tokens in _declarations(body) or []:
            names |= _declared(member, tokens)
    for index, token in enumerate(outer):
        ends = index + 1 == len(outer) or outer[index + 1] in ("=", "[", ",", ":")
        if (
            ends
            and _NAME.fullmatch(token)
            and "=" not in outer[max(index - 1, 0) : index]
        ):
            names.add(token)
    return names


def source_users(
    source: str, entry_points: Sequence[str]
) -> dict[str, frozenset[str]] | None:
    """The names that each of ``entry_points`` reaches in ``source``, which has no comments, or ``None``."""
    text, mentions = _without_directives(source)
    declarations = _declarations(text)
    if declarations is None or len(set(entry_points)) != len(entry_points):
        return None
    everywhere: set[str] = set()
    functions = set()
    for body, outer in declarations:
        names = _declared(body, outer)
        if not names or names <= {"in", "out", "operator"}:
            # ``layout(local_size_x = SIZE) in;`` and operators, which no name calls.
            everywhere |= _names(body)
            continue
        if _is_function(outer):
            functions |= names
        for name in names:
            mentions.setdefault(name, set()).update(_names(body))
    if not set(entry_points) <= functions:
        return None
    return {entry: _reached(mentions, {entry, *everywhere}) for entry in entry_points}


def _reached(mentions: Mapping[str, Iterable[str]], roots: Iterable[str]):
    """Everything that ``roots`` lead to in ``mentions``."""
    found = set(roots)
    waiting = list(found)
    while waiting:
        new = set(mentions.get(waiting.pop(), ())) - found
        found |= new
        waiting += new
    return frozenset(found)


def spirv_users(assembly: str) -> dict[str, frozenset[str]] | None:
    """The ids that each entry point of a SPIR-V module reaches, by the entry point's name, or ``None``."""
    mentions: dict[str, set[str]] = {}
    entries: dict[str, str] = {}
    modes: dict[str, set[str]] = {}
    workgroup_sizes = set()
    function = None
    for line in assembly.splitlines():
        match = _INSTRUCTION.match(line)
        if match is None:
            continue
        result, opcode, operands = match.groups()
        ids = set(_ID.findall(operands))
        if opcode == "OpEntryPoint":
            name = re.search(r'"((?:\\.|[^"\\])*)"', operands)
            if name is None or name.group(1) in entries:
                return None
            entries[name.group(1)] = _ID.search(operands).group()
        elif opcode in ("OpExecutionModeId", "OpExecutionMode"):
            modes.setdefault(_ID.search(operands).group(), set()).update(ids)
        elif opcode == "OpDecorate":
            if operands.split()[1:] == ["BuiltIn", "WorkgroupSize"]:
                workgroup_sizes |= ids
        elif opcode == "OpFunction":
            function = result
            mentions[function] = ids
        elif opcode == "OpFunctionEnd":
            function = None
        elif function is not None:
            mentions[function] |= ids
        elif result:
            mentions[result] = ids
    if not set(entries.values()) <= set(mentions):
        return None
    return {
        name: _reached(mentions, {root, *workgroup_sizes, *modes.get(root, ())})
        for name, root in entries.items()
    }


def with_entry_points(
    records: Iterable[Mapping[str, Any]], users: Mapping[str, frozenset[str]] | None
) -> list[dict[str, Any]]:
    """``records`` with the entry points that use each, where a file has several and the record names none yet.

    ``users`` has the names, or the ids of a SPIR-V module, that each entry point reaches.
    """
    if users is None or len(users) < 2:
        return [dict(record) for record in records]
    owned = []
    for record in records:
        metadata = dict(record.get("metadata") or {})
        if not metadata.keys() & {"entryPoint", "entryPoints"}:
            name = metadata.get("id", record.get("name"))
            owners = [entry for entry, reached in users.items() if name in reached]
            if len(owners) == 1:
                metadata.update(entryPoint=owners[0], entryPointScope="entry-point")
            else:
                scope = "shared" if owners else "unused"
                metadata.update(entryPoints=owners, entryPointScope=scope)
        owned.append({**record, "metadata": metadata})
    return owned
