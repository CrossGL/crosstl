"""Namespace-qualified names in the CUDA and HIP importers.

CUDA and HIP programs declare helpers, constants and types in namespaces (``namespace cfg { __device__ float
scale(float x); }``) and name them qualified: ``cfg::scale(x)``, ``cfg::inner::KM``, ``::cfg::bias[i]``. CrossGL has
no namespaces, so the importers declare every namespace member at program scope under its own name. They kept the
qualifier on each reference, though, which no target declares: CUDA, HIP and Metal output failed with ``use of
undeclared identifier 'cfg'`` (#3559).

:func:`strip_namespace_qualifiers` drops, before parsing, the qualifier of each reference to a namespace the
translation unit declares. The first name of a qualifier is looked up from the namespace the reference appears in,
then from each enclosing namespace, as in C++ ([basic.lookup.qual]): ``inner::KM`` inside ``cfg`` names
``cfg::inner::KM``. ``using namespace cfg;`` makes ``inner::KM`` name the same. A namespace alias of such a namespace (``namespace ci = cfg::inner;``) qualifies the same way. A
qualifier stays when it names a namespace the program does not declare (``std::``, ``cooperative_groups::``), when
the name after it is not mentioned in any block of that namespace (a library member of a reopened ``std``), and in
``using`` declarations and namespace alias definitions, which the parsers read themselves.

Where a structure has a member with the name, ``cfg::KM`` becomes ``::KM``, which still names the one in the program.
A call keeps the bare name as a :class:`~.hidden_names.NamespaceFunction` there, because ``::fminf(x, y)`` calls the
function of the library.

Because the members share one program scope, two namespaces, or a namespace and the global namespace, that declare
the same name would declare it twice. :func:`refuse_namespace_member_collisions` refuses that program with
:class:`NamespaceMemberCollisionError` instead of writing both declarations.
"""

from __future__ import annotations

from functools import cached_property

from .hidden_names import HiddenNames, NamespaceFunction, NamespaceValue
from .namespace_scan import (
    GLOBAL_NAMESPACE,
    NamespaceMemberCollisionError,
    NamespaceScan,
    parent_path,
)
from .separate_locals import separated_locals
from .separate_namespaces import separated_names
from .single_precision_calls import SINGLE_PRECISION_NAMES
from .token_scopes import TokenScopes

__all__ = [
    "NamespaceMemberCollisionError",
    "NamespaceScopes",
    "declared_names",
    "parse_step_declarations",
    "refuse_namespace_member_collisions",
    "step_declarations",
    "strip_namespace_qualifiers",
]


class NamespaceScopes:
    """The namespace around each token of a translation unit whose user-namespace qualifiers were stripped.

    ``paths[i]`` is the ``::``-joined path of the innermost namespace block around token ``i`` (``""`` for the
    global namespace). ``declarators`` maps the index of each name whose qualifier was stripped at namespace scope
    (outside any function or record body, initializer or parentheses) to ``(namespace, name)``: that name declares a
    member of the namespace outside its block, as ``float cfg::scale(float x) { ... }`` does. ``overloads`` are names
    that functions of several namespaces have together, which count as members of the global namespace. ``references``
    maps the index of every name whose qualifier was stripped to the namespace that the qualifier named.
    """

    def __init__(
        self, paths, declarators, overloads, imports, global_calls, references
    ):
        self.paths = paths
        self.declarators = declarators
        self.overloads = overloads
        self.references = references
        self.imports = {}
        for index, imported in imports.items():
            self.imports.setdefault(imported, []).append(index)
        self.global_calls = global_calls

    def reference_finder(self, tokens):
        """A function that gives :attr:`references` for a list made of ``tokens``, the returned ones, and of others."""
        # The tokens are kept, so that no other one gets the identity of one of them.
        kept = [(tokens[index], path) for index, path in self.references.items()]
        paths = {id(token): path for token, path in kept}

        def find(later, _kept=kept):
            return {
                index: paths[id(token)]
                for index, token in enumerate(later)
                if id(token) in paths
            }

        return find

    @property
    def has_namespaces(self):
        # Explicit global calls also need declaration order in a source
        # without any named namespace blocks.
        return self.global_calls or any(self.paths)

    def path_at(self, index):
        if 0 <= index < len(self.paths):
            return self.paths[index]
        return GLOBAL_NAMESPACE

    def declaration_path(self, name, start, end):
        """The namespace that declares ``name`` in the declaration written by tokens ``start`` to ``end``."""
        if name in self.overloads:
            return GLOBAL_NAMESPACE
        for index, (path, declarator) in self.declarators.items():
            if start <= index < end and declarator == name:
                return path
        return self.path_at(start)


def strip_namespace_qualifiers(tokens, kind, value, renamed):
    """Return ``(tokens, scopes)``: ``tokens`` without the qualifiers of references to user namespaces, and the
    :class:`NamespaceScopes` of the returned tokens.

    ``kind`` and ``value`` read a token's type (``"IDENTIFIER"``, ``"SCOPE"``, ``"NAMESPACE"``, ``"LBRACE"``, ...)
    and its text, and ``renamed(token, text)`` is the token with another text, so the CUDA lexer's tuples and the HIP
    lexer's token objects share this scan.
    """
    scan = NamespaceScan(
        [kind(token) for token in tokens], [value(token) for token in tokens]
    )
    program = TokenScopes(scan)
    names, overloads = separated_names(program)
    names = {**separated_locals(program), **names}
    if names:
        scan.rename(names)
        tokens = [
            renamed(token, names[index]) if index in names else token
            for index, token in enumerate(tokens)
        ]
    hidden = _HiddenMembers(scan)
    dropped, marked = set(scan.inline_words), {}
    declarators, references = {}, {}
    for index, name_index, resolved in scan.qualified_names():
        name = scan.values[name_index]
        # The importers know the library's functions as ``::sqrtf``.
        if resolved == GLOBAL_NAMESPACE and name_index not in names:
            # ``::fminf(x, y)`` may call an overload of the program too, which the types decide later.
            if (
                name in SINGLE_PRECISION_NAMES
                or not program.declares_global(name)
                or hidden.owner(index, name)
            ):
                continue
        references[name_index] = resolved
        dropped.update(range(index, name_index))
        text, keeps_scope = hidden.reference(index, name_index, resolved)
        if text is not name:
            marked[name_index] = text
        if keeps_scope:
            dropped.discard(name_index - 1)
        if scan.namespace_scope[index]:
            declarators[name_index] = (resolved, name)
    kept = [index for index in range(len(tokens)) if index not in dropped]
    renumbered = {index: position for position, index in enumerate(kept)}
    scopes = NamespaceScopes(
        [scan.paths[index] for index in kept],
        {renumbered[index]: entry for index, entry in declarators.items()},
        overloads,
        {renumbered[index]: entry for index, entry in scan.global_imports()},
        scan.has_global_calls(),
        {renumbered[index]: path for index, path in references.items()},
    )
    return [
        renamed(tokens[index], marked[index]) if index in marked else tokens[index]
        for index in kept
    ], scopes


class _HiddenMembers:
    """How to write the name of a namespace's member where a structure around it has a member with the name."""

    def __init__(self, scan):
        self.scan = scan

    @cached_property
    def offsets(self):
        return {index: offset for offset, index in enumerate(self.scan.significant)}

    @cached_property
    def names(self):
        """The :class:`HiddenNames` of the program, which counts the significant tokens only."""
        scan = self.scan
        # (namespace, name) -> the offsets of the name in the namespace itself, and in the ones in it.
        self.own, self.inner = {}, {}
        for offset, index in enumerate(scan.significant):
            path, name = scan.paths[index], scan.values[index]
            if scan.kinds[index] != "IDENTIFIER" or not scan.namespace_scope[index]:
                continue
            self.own.setdefault((path, name), []).append(offset)
            while path:
                path = parent_path(path)
                self.inner.setdefault((path, name), []).append(offset)
        return HiddenNames(
            [scan.kinds[index] == "IDENTIFIER" for index in scan.significant],
            [scan.values[index] for index in scan.significant],
        )

    def owner(self, index, name):
        """The structure around the token ``index`` that has a member ``name``, or ``None``."""
        return self.names.hides(self.offsets[index], name)

    def declares(self, kind, path, name):
        """Whether the namespace ``path``, or one in it, whose members it can have, declares ``name`` as a ``kind``."""
        places = self.own.get((path, name)) or self.inner.get((path, name), ())
        return any(map(kind, places))

    def reference(self, index, name_index, path):
        """``(text, whether "::" stays in front)`` for the name that the namespace ``path`` qualifies from ``index``."""
        name = self.scan.values[name_index]
        owner = self.owner(index, name)
        if owner is None or self.declares(self.names.declares_type, path, name):
            return name, False
        offset = self.offsets[name_index]
        before_angle = self.names.text(offset + 1) == "<"
        template = before_angle and self.declares(
            self.names.declares_template, path, name
        )
        if self.names.calls(offset, template):
            return NamespaceFunction(name), False
        text = NamespaceValue(name) if before_angle and not template else name
        return text, name not in owner.functions


def _named_items(item):
    if isinstance(item, (list, tuple)):
        for entry in item:
            yield from _named_items(entry)
        return
    name = getattr(item, "name", None)
    if isinstance(name, str) and name and "::" not in name:
        yield item


def declared_names(item):
    """The unqualified names a parsed program-scope declaration ``item`` declares."""
    for declaration in _named_items(item):
        yield declaration.name


def _record_global_lookup(scopes, item, path, start, end):
    """Mark the first token where an explicit global call can reach this function."""
    from ..common_ast import FunctionNode

    if not isinstance(item, FunctionNode):
        return
    item.namespace_offset = start
    # A global definition is visible immediately. A namespace
    # member becomes visible to ::name through a subsequent using-
    # declaration, never just because its name was flattened.
    item.global_lookup_offset = start
    if path:
        item.global_lookup_offset = next(
            (
                index
                for index in scopes.imports.get((path, item.name), ())
                if index >= end
            ),
            None,
        )


def step_declarations(scopes, start, end, items):
    """Yield ``(name, namespace path)`` for the declarations ``items`` parsed from tokens ``start`` to ``end``."""
    for item in _named_items(items):
        path = scopes.declaration_path(item.name, start, end)
        if scopes.global_calls:
            _record_global_lookup(scopes, item, path, start, end)
        yield item.name, path


def parse_step_declarations(scopes, steps, end, lists):
    """Yield ``(name, namespace path)`` for each declaration a program-scope parse loop read.

    ``steps`` holds, for each step of the loop, the index of its first token and the lengths of ``lists`` (the
    loop's declaration lists) before the step; ``end`` is the index after the last step.
    """
    bounds = list(steps) + [(end, *(len(items) for items in lists))]
    for (start, *counts), (finish, *next_counts) in zip(bounds, bounds[1:]):
        for items, first, last in zip(lists, counts, next_counts):
            yield from step_declarations(scopes, start, finish, items[first:last])


def refuse_namespace_member_collisions(declarations):
    """Refuse a program that declares one name in two namespaces.

    ``declarations`` yields ``(name, namespace path)`` for each program-scope declaration, ``""`` for the global
    namespace. The importers declare every namespace member at program scope, so the two declarations would collide.
    """
    owners = {}
    for name, path in declarations:
        owners.setdefault(name, [])
        if path not in owners[name]:
            owners[name].append(path)
    for name, paths in owners.items():
        if len(paths) > 1:
            described = " and ".join(
                f"namespace '{path}'" if path else "the global namespace"
                for path in paths[:2]
            )
            raise NamespaceMemberCollisionError(
                f"'{name}' is declared in {described}: CrossGL has no namespaces, so the CUDA and HIP importers "
                "declare namespace members at program scope under their own names and cannot declare both; "
                "rename one of them"
            )
