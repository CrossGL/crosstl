"""Definitions of a program's external functions, taken from the other files of its library.

Metal compiles each file of a library on its own and links the functions, so a file may call a function that it only
declares (``@external half3 tonemap(half3 colour);``, see :mod:`.external_functions`). Targets whose programs are complete
need the definition in the same program. :func:`link_external_functions` copies it from the translation of the file that
defines it, with the structures, enumerations, constants and functions it uses.

A declaration that both files hold, as those of a common header, stays the program's own. A declaration of the other file
whose name means something else in the program (each file may have its own ``static`` helper of one name) is renamed.
As for a linker, two definitions of one function are an error.
"""

from __future__ import annotations

import copy
import functools
import os
import re
from pathlib import Path, PurePath

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declared_types import _nodes
from .external_functions import LINKING_TARGETS, is_external_function

__all__ = [
    "LINKED_SOURCES_OPTION",
    "LinkedSource",
    "RepeatedDefinitionError",
    "link_external_functions",
    "link_sources",
    "split_linked_sources",
]

LINKED_SOURCES_OPTION = "linked_sources"

_NOT_COMPARED = frozenset(
    {"parent", "annotations", "source_location", "expression_type"}
)
_DECLARATION_LISTS = ("structs", "global_variables", "constants", "functions")


class RepeatedDefinitionError(TranslationDiagnostic):
    """An external function that several linked sources define."""

    def __init__(self, name, paths, *, source_location=None):
        self.function_name = name
        self.source_location = source_location
        super().__init__(
            f"function '{name}' is external, and more than one linked source defines it: {', '.join(paths)}",
            code=f"{CODE_PREFIX}external-function-repeated",
        )


def split_linked_sources(source_options):
    """The paths of the source option ``linked_sources``, and the other options."""
    if not source_options or LINKED_SOURCES_OPTION not in source_options:
        return (), source_options
    options = dict(source_options)
    linked = options.pop(LINKED_SOURCES_OPTION) or ()
    return (
        [linked] if isinstance(linked, (str, PurePath, LinkedSource)) else list(linked)
    ), options


class LinkedSource:
    """A linked file whose caller knows how to translate it: ``load()`` gives its CrossGL program."""

    def __init__(self, path, load):
        self.path = os.fspath(path)
        self.load = load


def link_sources(program, path, linked_sources, target, load) -> None:
    """Define the external functions of ``program``, read from ``path``, with those of the files ``linked_sources``.

    ``load(path)`` translates a file to a CrossGL program, unless the entry is a :class:`LinkedSource`. Only the files
    that name an external function are read, or all of them when a function is still not defined then, as an included
    file can hold its definition. Metal output calls the function in the translation of the other file instead.
    """
    if not linked_sources or target in LINKING_TARGETS or not _externals(program):
        return
    loads = {}
    for linked in linked_sources:
        if isinstance(linked, LinkedSource):
            loads[os.path.abspath(linked.path)] = linked.load
        else:
            absolute = os.path.abspath(linked)
            loads[absolute] = functools.partial(load, absolute)
    loads.pop(os.path.abspath(path), None)
    naming = [linked for linked in loads if _names_any(linked, _externals(program))]
    for group in (naming, [linked for linked in loads if linked not in naming]):
        if group and _externals(program):
            link_external_functions(
                program, [(linked, loads[linked]()) for linked in group]
            )


def _names_any(path, externals) -> bool:
    """Whether the text of the file ``path`` holds the name of one of ``externals``."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    names = "|".join(re.escape(function.name) for function in externals)
    return re.search(rf"\b(?:{names})\b", text) is not None


def _externals(program) -> list:
    """The functions that ``program`` declares and another file defines."""
    return [
        node
        for node in getattr(program, "functions", None) or []
        if is_external_function(node)
    ]


def link_external_functions(program, libraries) -> None:
    """Define the external functions of ``program`` with those of ``libraries``, pairs of a path and its program.

    A function that no library defines stays external.
    """
    externals = _externals(program)
    if not externals:
        return
    linker = _Linker(program, [_Unit(path, library) for path, library in libraries])
    for declaration in externals:
        linker.define(declaration)


class _Unit:
    """The declarations of one file by the names that refer to them, each with its list in the program."""

    def __init__(self, path, program):
        self.path = str(path)
        self.by_name = {}
        for field in _DECLARATION_LISTS:
            for declaration in getattr(program, field, None) or []:
                for name in _names_declared(declaration):
                    self.by_name.setdefault(name, []).append((declaration, field))

    def functions(self, name):
        return [
            node for node, field in self.by_name.get(name, ()) if field == "functions"
        ]


class _Linker:
    def __init__(self, program, libraries):
        self.program = program
        self.own = _Unit("", program)
        self.libraries = libraries
        # The names of entry points and of stage declarations are taken too.
        self.taken = set(self.own.by_name)
        self.taken.update(
            node.name
            for node in _nodes(program)
            if isinstance(node, (A.FunctionNode, A.StructNode, A.VariableNode))
        )
        # The program's name for each name of a unit whose declarations it has, its own or copied ones.
        self.names = {}
        self.copied = set()
        self.compared = {}

    def define(self, declaration):
        """Replace the external ``declaration`` by its definition, if a library has one."""
        found = self.definition(declaration)
        if found is None:
            return
        self.program.functions.remove(declaration)
        self.bring_definition(*found)

    def bring_definition(self, unit, definition):
        name = definition.name
        # The linker's name for the function, so every overload of the file keeps it.
        self.names[id(unit), name] = name
        self.taken.add(name)
        self.copy(unit, definition, "functions")

    def definition(self, declaration):
        """The unit and function that define the external ``declaration``, or None."""
        found = [
            (unit, function)
            for unit in self.libraries
            for function in unit.functions(declaration.name)
            if not is_external_function(function)
            and _same_signature(function, declaration)
        ]
        if len(found) > 1:
            raise RepeatedDefinitionError(
                declaration.name,
                [unit.path for unit, _function in found],
                source_location=getattr(declaration, "source_location", None),
            )
        return found[0] if found else None

    def copy(self, unit, declaration, field):
        """Add ``declaration`` of ``unit`` to the program, behind everything it refers to."""
        if id(declaration) in self.copied:
            return
        self.copied.add(id(declaration))
        names = {name: self.name(unit, name) for name in _names_declared(declaration)}
        for name in _names_used(declaration):
            if name not in names and name in unit.by_name:
                names[name] = self.bring(unit, name)
        copied = copy.deepcopy(declaration)
        _rename(copied, names)
        getattr(self.program, field).append(copied)

    def bring(self, unit, name):
        """The program's name for what ``name`` means in ``unit``, whose declarations are added where needed."""
        declarations = unit.by_name[name]
        for declaration, field in declarations:
            if field == "functions" and is_external_function(declaration):
                self.bring_external(declaration)
        declarations = [
            (declaration, field)
            for declaration, field in declarations
            if not (field == "functions" and is_external_function(declaration))
        ]
        if (id(unit), name) not in self.names and all(
            self.has_same(unit, declaration) for declaration, _field in declarations
        ):
            return name
        new_name = self.name(unit, name)
        for declaration, field in declarations:
            self.copy(unit, declaration, field)
        return new_name

    def name(self, unit, name):
        key = id(unit), name
        if key not in self.names:
            new_name, number = name, 0
            stem = re.sub(r"\W+", "_", PurePath(unit.path).stem).strip("_") or "linked"
            while new_name in self.taken:
                number += 1
                new_name = f"{name}_{stem}{number if number > 1 else ''}"
            self.taken.add(new_name)
            self.names[key] = new_name
        return self.names[key]

    def bring_external(self, declaration):
        """Define a function that a library calls: the program's own, that of a third file, or none."""
        name = declaration.name
        if any(
            _same_signature(function, declaration)
            for function in self.program.functions
            if function.name == name
        ):
            return
        found = self.definition(declaration)
        if found is not None:
            self.bring_definition(*found)
        else:
            self.program.functions.append(copy.deepcopy(declaration))

    def has_same(self, unit, declaration):
        """Whether the program declares the same as ``declaration`` of ``unit``, with all that it refers to."""
        known = self.compared.get(id(declaration))
        if known is not None:
            return known
        self.compared[id(declaration)] = True  # A declaration that refers to itself.
        names = _names_declared(declaration)
        same = any(
            _same_tree(own, declaration)
            for own, _field in self.own.by_name.get(names[0], ())
        ) and all(
            self.has_same(unit, needed)
            for name in _names_used(declaration)
            for needed, _field in unit.by_name.get(name, ())
        )
        self.compared[id(declaration)] = same
        return same


def _names_declared(declaration):
    names = [declaration.name] if declaration.name else []
    if isinstance(declaration, A.EnumNode):
        names += [variant.name for variant in declaration.variants]
    return names


def _same_signature(first, second):
    """Whether two functions of one name have the same parameter types."""
    left, right = first.parameters or [], second.parameters or []
    return len(left) == len(right) and all(
        _same_tree(one.param_type, other.param_type) for one, other in zip(left, right)
    )


def _same_tree(first, second):
    """Whether two trees were written alike."""
    pending = [(first, second)]
    seen = set()
    while pending:
        one, other = pending.pop()
        if one is other or (id(one), id(other)) in seen:
            continue
        if type(one) is not type(other):
            return False
        seen.add((id(one), id(other)))
        if isinstance(one, (list, tuple)):
            if len(one) != len(other):
                return False
            pending.extend(zip(one, other))
        elif isinstance(one, dict):
            if one.keys() != other.keys():
                return False
            pending.extend((value, other[key]) for key, value in one.items())
        elif isinstance(one, A.ASTNode):
            left, right = (
                {
                    key: value
                    for key, value in vars(node).items()
                    if key not in _NOT_COMPARED
                }
                for node in (one, other)
            )
            pending.append((left, right))
        elif one != other:
            return False
    return True


def _names_used(declaration):
    """The names in ``declaration`` that may refer to other declarations, in the order of the text.

    The name of a local counts as well, although it may hide a declaration of the file: the copy then declares more than
    it needs.
    """
    names = {}
    for node in _nodes(declaration):
        if isinstance(node, (A.NamedType, A.IdentifierNode)):
            names[_unscoped(node.name)] = None
        elif isinstance(node, A.FunctionCallNode) and isinstance(node.function, str):
            names[node.function] = None
    return names


def _unscoped(name):
    """``Mode`` of an enumerator ``Mode::Plain``, and every other name as it is."""
    return name.partition("::")[0] if isinstance(name, str) else name


def _rename(declaration, names):
    changed = {old: new for old, new in names.items() if old != new}
    if not changed:
        return
    renamed = (
        *(A.NamedType, A.IdentifierNode, A.VariableNode, A.ParameterNode),
        *(A.FunctionNode, A.StructNode, A.EnumNode, A.EnumVariantNode),
    )
    for node in _nodes(declaration):
        if isinstance(node, renamed) and _unscoped(node.name) in changed:
            name = _unscoped(node.name)
            node.name = changed[name] + node.name[len(name) :]
            if isinstance(node, A.IdentifierNode):
                node.identifier = node.name
        elif isinstance(node, A.FunctionCallNode) and node.function in changed:
            node.function = node.name = changed[node.function]
