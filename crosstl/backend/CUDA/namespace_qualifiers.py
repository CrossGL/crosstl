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

from functools import lru_cache

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hidden_names import HiddenNames, NamespaceFunction, NamespaceValue

__all__ = [
    "NamespaceMemberCollisionError",
    "NamespaceScopes",
    "declared_names",
    "parse_step_declarations",
    "refuse_namespace_member_collisions",
    "step_declarations",
    "strip_namespace_qualifiers",
]

GLOBAL_NAMESPACE = ""
# Tokens that carry no syntax for this scan (the HIP lexer keeps line ends).
_INSIGNIFICANT_KINDS = frozenset({"NEWLINE", "COMMENT"})


class NamespaceMemberCollisionError(TranslationDiagnostic):
    """Two CUDA or HIP namespaces declare the same name, which one CrossGL program scope cannot hold twice."""

    code = f"{CODE_PREFIX}namespace-member-collision"


class NamespaceScopes:
    """The namespace around each token of a translation unit whose user-namespace qualifiers were stripped.

    ``paths[i]`` is the ``::``-joined path of the innermost namespace block around token ``i`` (``""`` for the
    global namespace). ``declarators`` maps the index of each name whose qualifier was stripped at namespace scope
    (outside any function or record body, initializer or parentheses) to ``(namespace, name)``: that name declares a
    member of the namespace outside its block, as ``float cfg::scale(float x) { ... }`` does. ``references`` maps the
    index of every name whose qualifier was stripped to the namespace that the qualifier named.
    """

    def __init__(
        self,
        paths,
        declarators=None,
        imports=None,
        global_calls=False,
        references=None,
    ):
        self.paths = paths
        self.declarators = declarators or {}
        self.references = references or {}
        self.imports = {}
        for index, imported in (imports or {}).items():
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
        for index, (path, declarator) in self.declarators.items():
            if start <= index < end and declarator == name:
                return path
        return self.path_at(start)


def _join(parent, name):
    return f"{parent}::{name}" if parent else name


def _parent(path):
    return path.rpartition("::")[0]


def strip_namespace_qualifiers(tokens, kind, value, renamed):
    """Return ``(tokens, scopes)``: ``tokens`` without the qualifiers of references to user namespaces, and the
    :class:`NamespaceScopes` of the returned tokens.

    ``kind`` and ``value`` read a token's type (``"IDENTIFIER"``, ``"SCOPE"``, ``"NAMESPACE"``, ``"LBRACE"``, ...)
    and its text, and ``renamed`` makes a token with another text, so the CUDA lexer's tuples and the HIP lexer's token
    objects share this scan.
    """
    kinds = [kind(token) for token in tokens]
    values = [value(token) for token in tokens]
    significant = [
        index
        for index, token_kind in enumerate(kinds)
        if token_kind not in _INSIGNIFICANT_KINDS
    ]

    def at(offset):
        if 0 <= offset < len(significant):
            index = significant[offset]
            return kinds[index], values[index]
        return None, None

    namespace_paths = set()
    aliases = {}
    # Scope -> the namespaces that ``using namespace`` makes visible in it ([namespace.udir]).
    directives = {}

    def resolve_namespace(first, scope, leading_scope):
        """The user namespace path that ``first`` names when looked up from ``scope``, or ``None``."""
        candidates = [first]
        if not leading_scope:
            candidates = []
            while True:
                candidates.append(_join(scope, first))
                candidates += [_join(used, first) for used in directives.get(scope, ())]
                if not scope:
                    break
                scope = _parent(scope)
        for candidate in candidates:
            if candidate in namespace_paths:
                return candidate
            if candidate in aliases:
                return aliases[candidate]
        return None

    # Pass 1: namespace blocks, namespace aliases, and the names each namespace block mentions.
    paths = [GLOBAL_NAMESPACE] * len(tokens)
    namespace_scope = [True] * len(tokens)
    mentions = {}
    skipped = set()
    namespace_braces = {}
    # One entry per open brace: the namespace path it opens, or None for any other brace.
    stack = []
    paren_depth = 0
    offset = 0
    previous_index = 0
    global_calls = False
    while offset < len(significant):
        index = significant[offset]
        path = next((entry for entry in reversed(stack) if entry is not None), "")
        for position in range(previous_index, index + 1):
            paths[position] = path
            namespace_scope[position] = None not in stack and paren_depth == 0
        previous_index = index + 1
        token_kind = kinds[index]
        if (
            token_kind == "SCOPE"
            and at(offset - 1)[0] != "IDENTIFIER"
            and at(offset + 1)[0] == "IDENTIFIER"
            and at(offset + 2)[0] == "LPAREN"
        ):
            global_calls = True
        if token_kind == "NAMESPACE":
            if at(offset - 1)[1] == "using":
                used = _directive(offset, path, at, resolve_namespace)
                if used is not None:
                    directives.setdefault(path, []).append(used)
            offset = _scan_namespace_head(
                offset,
                path,
                at,
                significant,
                skipped,
                namespace_braces,
                aliases,
                resolve_namespace,
                namespace_paths,
            )
            continue
        if token_kind == "LBRACE":
            block_path = namespace_braces.pop(index, None)
            if block_path is not None:
                namespace_paths.add(block_path)
            stack.append(block_path)
        elif token_kind == "RBRACE":
            if stack:
                stack.pop()
        elif token_kind == "LPAREN":
            paren_depth += 1
        elif token_kind == "RPAREN" and paren_depth > 0:
            paren_depth -= 1
        elif token_kind == "IDENTIFIER" and path:
            # A name mentioned in a namespace block is a member of it and of each namespace around it (an inline
            # namespace's members are members of the enclosing one).
            mention_path = path
            while mention_path:
                mentions.setdefault(mention_path, set()).add(values[index])
                mention_path = _parent(mention_path)
        offset += 1
    for position in range(previous_index, len(tokens)):
        paths[position] = GLOBAL_NAMESPACE

    if not namespace_paths:
        return list(tokens), NamespaceScopes(paths, global_calls=global_calls)

    # Pass 2: drop each qualifier that names a user namespace.
    hidden = HiddenNames(
        [kinds[index] == "IDENTIFIER" for index in significant],
        [values[index] for index in significant],
    )

    # (namespace, name) -> the places of the name in the namespace itself, and in the ones in it.
    own, inner = {}, {}
    for offset, index in enumerate(significant):
        path = paths[index]
        if kinds[index] != "IDENTIFIER" or not namespace_scope[index] or not path:
            continue
        own.setdefault((path, values[index]), []).append(offset)
        while _parent(path):
            path = _parent(path)
            inner.setdefault((path, values[index]), []).append(offset)

    @lru_cache(maxsize=None)
    def declares(kind, path, name):
        """Whether the namespace ``path``, or one in it, whose members it can have, declares ``name`` as a ``kind``."""
        places = own.get((path, name)) or inner.get((path, name), ())
        return any(map(kind, places))

    dropped, marked = set(), {}
    declarators = {}
    references = {}
    imports = {}
    next_using = None
    for offset, index in enumerate(significant):
        if index in skipped or index in dropped:
            continue
        leading_scope = kinds[index] == "SCOPE"
        first_offset = offset + 1 if leading_scope else offset
        first_kind, first_value = at(first_offset)
        if first_kind != "IDENTIFIER" or at(first_offset + 1)[0] != "SCOPE":
            continue
        previous_kind, previous_value = at(offset - 1)
        if previous_kind == "SCOPE":
            continue
        using = (
            offset == next_using
            or previous_kind == "IDENTIFIER"
            and previous_value == "using"
        )
        if (
            leading_scope
            and not using
            and (previous_kind == "IDENTIFIER" or previous_value == ">")
        ):
            continue
        resolved = resolve_namespace(first_value, paths[index], leading_scope)
        if resolved is None:
            continue
        name_offset = first_offset + 2
        while True:
            name_kind, name_value = at(name_offset)
            if name_kind != "IDENTIFIER" or at(name_offset + 1)[0] != "SCOPE":
                break
            nested = _join(resolved, name_value)
            if nested not in namespace_paths:
                break
            resolved = nested
            name_offset += 2
        name_kind, name_value = at(name_offset)
        if name_kind != "IDENTIFIER" or name_value not in mentions.get(resolved, ()):
            continue
        if using:
            # A global using-declaration introduces the member for qualified
            # lookup. A using-directive or a block-local import does not.
            if namespace_scope[index] and not paths[index]:
                imports[index] = (resolved, name_value)
            if at(name_offset + 1)[1] == ",":
                next_using = name_offset + 2
            continue
        name_index = significant[name_offset]
        references[name_index] = resolved
        dropped.update(range(index, name_index))
        owner = hidden.hides(offset, name_value)
        if owner is not None and not declares(
            hidden.declares_type, resolved, name_value
        ):
            before_angle = at(name_offset + 1)[1] == "<"
            template = before_angle and declares(
                hidden.declares_template, resolved, name_value
            )
            if hidden.calls(name_offset, template):
                marked[name_index] = NamespaceFunction(name_value)
            else:
                if before_angle and not template:
                    marked[name_index] = NamespaceValue(name_value)
                if name_value not in owner.functions:
                    dropped.discard(significant[name_offset - 1])
        if namespace_scope[index]:
            declarators[name_index] = (resolved, name_value)

    if not dropped:
        return list(tokens), NamespaceScopes(
            paths, imports=imports, global_calls=global_calls
        )
    kept = [index for index in range(len(tokens)) if index not in dropped]
    renumbered = {index: position for position, index in enumerate(kept)}
    scopes = NamespaceScopes(
        [paths[index] for index in kept],
        {renumbered[index]: entry for index, entry in declarators.items()},
        {renumbered[index]: entry for index, entry in imports.items()},
        global_calls=global_calls,
        references={renumbered[index]: path for index, path in references.items()},
    )
    return [
        renamed(tokens[index], marked[index]) if index in marked else tokens[index]
        for index in kept
    ], scopes


def _directive(offset, path, at, resolve_namespace):
    """The user namespace of ``using namespace a::b;``, whose ``namespace`` is at ``offset``, or ``None``."""
    offset += 1
    leading_scope = at(offset)[0] == "SCOPE"
    offset += leading_scope
    used = resolve_namespace(at(offset)[1], path, leading_scope)
    while used is not None and at(offset + 1)[0] == "SCOPE":
        offset += 2
        used = _join(used, at(offset)[1])
    return used


def _scan_namespace_head(
    offset,
    path,
    at,
    significant,
    skipped,
    namespace_braces,
    aliases,
    resolve_namespace,
    namespace_paths,
):
    """Read ``namespace a::b {`` or ``namespace alias = target;`` at ``offset``; return the offset after its head."""
    names = []
    cursor = offset + 1
    while True:
        next_kind, next_value = at(cursor)
        if next_kind == "IDENTIFIER":
            names.append(next_value)
        elif next_kind not in {"SCOPE", "INLINE"}:
            break
        cursor += 1
    skipped.update(significant[position] for position in range(offset + 1, cursor))
    next_kind, _ = at(cursor)
    if next_kind == "LBRACE":
        block_path = path
        for name in names:
            block_path = _join(block_path, name)
        namespace_braces[significant[cursor]] = block_path
        return cursor
    if next_kind != "ASSIGN" or len(names) != 1:
        return cursor

    # ``namespace alias = target;`` names the target where the target is a user namespace.
    end = cursor + 1
    leading_scope = at(end)[0] == "SCOPE"
    if leading_scope:
        end += 1
    parts = []
    while at(end)[0] == "IDENTIFIER":
        parts.append(at(end)[1])
        end += 1
        if at(end)[0] != "SCOPE":
            break
        end += 1
    skipped.update(significant[position] for position in range(cursor, end))
    if parts:
        target = resolve_namespace(parts[0], path, leading_scope)
        for part in parts[1:]:
            if target is None:
                break
            target = _join(target, part)
            if target not in namespace_paths:
                target = None
        if target is not None:
            aliases[_join(path, names[0])] = target
    return end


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
