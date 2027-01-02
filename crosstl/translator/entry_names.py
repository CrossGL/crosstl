"""The names of entry points that CrossGL's text cannot hold: ``@stage_entry("compute") void compute_()``.

``kernel void compute(...)`` is a good name in Metal, and a keyword in CrossGL. An importer writes such an entry point
under another name, or as ``main`` where it is the only one of its stage, and gives its own name to ``@stage_entry``.
The host asks for the entry by that name, and it is the name that the output should have.

:func:`restore_entry_names` gives a parsed program its names back. An entry keeps the changed name where something
else in the program has or calls the old one, as with a kernel ``step`` that calls the built-in function ``step``.
:func:`entry_name` still finds it by the name in the source. Metal and SPIR-V keep the names of entry points and of
built-in functions apart, so their output has the source's name all the same (:func:`output_entry_name`).
"""

from __future__ import annotations

import re
from collections import Counter

from .ast import ASTNode, AttributeNode, FunctionCallNode, FunctionNode, ShaderNode

__all__ = [
    "SOURCE_NAME",
    "entry_name",
    "entry_source_name",
    "has_source_entry_names",
    "output_entry_name",
    "restore_entry_names",
    "stage_entry_attribute",
]

SOURCE_NAME = "source_name"
# The name in the source, where the program only calls a built-in function by it.
_OUTPUT_NAME = "entry_output_name"
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def stage_entry_attribute(source, written) -> str:
    """``stage_entry``, with the name ``source`` of the entry in its own language where the text has another."""
    if not source or str(source) == str(written):
        return "stage_entry"
    return f'stage_entry("{source}")'


def entry_source_name(attributes):
    """The name that ``@stage_entry("name")`` gives in ``attributes``, or ``None``."""
    for attribute in attributes:
        if attribute.name == "stage_entry" and attribute.arguments:
            value = getattr(attribute.arguments[0], "value", None)
            if isinstance(value, str):
                return value.strip('"')
    return None


def _entries(program):
    """The entry points of ``program`` whose own name the text could not hold."""
    if not isinstance(program, ShaderNode):
        return []
    functions = list(program.functions or [])
    for stage in (program.stages or {}).values():
        functions.append(getattr(stage, "entry_point", None))
    return [
        function
        for function in functions
        if isinstance(function, FunctionNode)
        and (function.annotations or {}).get(SOURCE_NAME)
    ]


def has_source_entry_names(program):
    """Whether selecting an entry can require a lookup by its source name."""
    return bool(_entries(program))


def _names(program, entries):
    """What ``program`` declares or reads outside of the declarations of ``entries``, and what it calls."""
    names, called = set(), set()
    skipped = {id(entry) for entry in entries}
    pending = [program]
    while pending:
        item = pending.pop()
        if isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, ASTNode):
            name = getattr(item, "name", None)
            if isinstance(item, FunctionCallNode):
                callee = item.function
                called.add(getattr(callee, "name", callee))
                skipped.add(id(callee))
            elif isinstance(item, AttributeNode):
                pass
            elif isinstance(name, str) and id(item) not in skipped:
                names.add(name)
            pending.extend(
                value for key, value in vars(item).items() if key != "annotations"
            )
    return names, called


def restore_entry_names(program) -> None:
    """Give the entry points of ``program`` the names of the source where nothing else has them."""
    entries = _entries(program)
    if not entries:
        return
    declared, called = _names(program, entries)
    sources = [entry.annotations[SOURCE_NAME] for entry in entries]
    counts = Counter(sources)
    for entry, source in zip(entries, sources):
        if (
            source in declared
            or counts[source] > 1
            or not _IDENTIFIER.fullmatch(source)
        ):
            continue
        if source in called:
            entry.annotations[_OUTPUT_NAME] = source
            continue
        entry.name = source
        entry.preserve_stage_entry_name = True
        del entry.annotations[SOURCE_NAME]


def output_entry_name(function):
    """The name of the entry point ``function`` in a language that lets it be called like a built-in function."""
    annotations = getattr(function, "annotations", None) or {}
    return annotations.get(_OUTPUT_NAME) or function.name


def entry_name(program, name):
    """The name in ``program`` of the entry point that the source calls ``name``."""
    if isinstance(name, (list, tuple)) and len(name) == 0:
        return []
    return _resolve_name(_entries(program), name)


def _resolve_name(entries, name):
    # A selection may name every kernel. Keep their source names only for this
    # lookup, since later passes can change the set of entries.
    if isinstance(name, (list, tuple)):
        return [_resolve_name(entries, item) for item in name]
    for entry in entries:
        if entry.annotations[SOURCE_NAME] == name:
            return entry.name
    return name
