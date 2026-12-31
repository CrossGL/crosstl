"""The namespaces of a CUDA or HIP translation unit, read from its tokens.

:class:`NamespaceScan` knows the namespace around each token, the names each namespace mentions, and what a namespace
name stands for at each token: a namespace of the program, an alias (``namespace ci = cfg::inner;``) or a namespace
that ``using namespace cfg;`` makes visible. An alias or a directive in a function counts up to the end of its block.
"""

from __future__ import annotations

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = [
    "GLOBAL_NAMESPACE",
    "NamespaceMemberCollisionError",
    "NamespaceScan",
    "joined_path",
    "parent_path",
]

GLOBAL_NAMESPACE = ""
# Tokens that carry no syntax for this scan (the HIP lexer keeps line ends).
_INSIGNIFICANT_KINDS = frozenset({"NEWLINE", "COMMENT"})


class NamespaceMemberCollisionError(TranslationDiagnostic):
    """Two CUDA or HIP namespaces declare the same name, which one CrossGL program scope cannot hold twice."""

    code = f"{CODE_PREFIX}namespace-member-collision"


def joined_path(parent, name):
    return f"{parent}::{name}" if parent else name


def parent_path(path):
    return path.rpartition("::")[0]


class NamespaceScan:
    """``kinds`` and ``values`` are the kinds and the texts of all tokens.

    ``significant`` holds the indices of the tokens that carry syntax, ``paths`` the ``::``-joined path of the
    namespace around each token, and ``namespace_scope`` whether the token stands outside any function, record,
    initializer and parentheses. ``namespaces`` are the paths of the program's namespaces.
    """

    def __init__(self, kinds, values):
        self.kinds, self.values = kinds, values
        self.significant = [
            index
            for index, kind in enumerate(kinds)
            if kind not in _INSIGNIFICANT_KINDS
        ]
        self.paths = [GLOBAL_NAMESPACE] * len(kinds)
        self.namespace_scope = [True] * len(kinds)
        self.namespaces = set()
        # The offset of the brace that opens each namespace block.
        self.blocks = set()
        # Alias path -> its entries ``[namespace, first offset, last offset]``.
        self.aliases = {}
        # Scope -> the namespaces that ``using namespace`` makes visible in it ([namespace.udir]), as such entries.
        self.directives = {}
        self.mentions = {}
        # The index of each ``inline`` in the head of a namespace.
        self.inline_words = set()
        self._skipped = set()
        self._renamed = {}
        # One entry per open brace: the namespace path it opens, or None, and the entries that end with it.
        self._open = []
        self._read_blocks()

    def at(self, offset):
        if 0 <= offset < len(self.significant):
            index = self.significant[offset]
            return self.kinds[index], self.values[index]
        return None, None

    def visible_directives(self, scope, offset):
        """The namespaces whose names ``using namespace`` in ``scope`` makes visible at ``offset``."""
        return [
            used
            for used, start, end in self.directives.get(scope, ())
            if start <= offset < end
        ]

    def resolve_namespace(self, first, scope, leading_scope, offset):
        """The user namespace path that ``first`` names when looked up from ``scope``, or ``None``."""
        candidates = [first]
        if not leading_scope:
            candidates = []
            while True:
                candidates.append(joined_path(scope, first))
                candidates += [
                    joined_path(used, first)
                    for used in self.used_namespaces(scope, offset)
                ]
                if not scope:
                    break
                scope = parent_path(scope)
        for candidate in candidates:
            if candidate in self.namespaces:
                return candidate
            for target, start, end in reversed(self.aliases.get(candidate, ())):
                if start <= offset < end:
                    return target
        return None

    def rename(self, names) -> None:
        """Give the token at each index of ``names`` its new text."""
        for index, name in names.items():
            self.values[index] = name
        self._renamed = names

    def qualified_names(self):
        """Yield ``(first index, name index, namespace path)`` for each name that a user namespace qualifies.

        ``::f`` names a member of the global namespace, also where the program does not declare it.
        """
        behind, using = -1, False
        for offset, index in enumerate(self.significant):
            using = self.at(offset)[1] == "using" or (
                using and self.at(offset)[1] not in ("=", ";")
            )
            if using or index in self._skipped or index < behind:
                continue
            kind, _ = self.at(offset)
            leading_scope = kind == "SCOPE"
            first = offset + 1 if leading_scope else offset
            if self.at(first)[0] != "IDENTIFIER" or not (
                leading_scope or self.at(first + 1)[0] == "SCOPE"
            ):
                continue
            previous_kind, previous_value = self.at(offset - 1)
            if previous_kind == "SCOPE":
                continue
            if leading_scope and (
                previous_kind == "IDENTIFIER" or previous_value == ">"
            ):
                continue
            if self.at(first + 1)[0] != "SCOPE":
                name, resolved = first, GLOBAL_NAMESPACE
            else:
                name, resolved = self.qualified_name(
                    first, self.paths[index], leading_scope
                )
                if (
                    resolved is None
                    or self.at(name)[0] != "IDENTIFIER"
                    or not self.mentioned(resolved, name)
                ):
                    continue
            behind = self.significant[name]
            yield index, behind, resolved

    def global_imports(self):
        """Yield ``(first index, (namespace path, name))`` for each name that a global ``using a::f, b::g;`` declares.

        That makes ``::f`` name the member. A directive or a declaration in a block does not.
        """
        for offset, index in enumerate(self.significant):
            if self.at(offset) != ("IDENTIFIER", "using"):
                continue
            first = offset + 1
            while self.at(first)[0] in ("IDENTIFIER", "SCOPE"):
                start = self.significant[first]
                leading_scope = self.at(first)[0] == "SCOPE"
                first += leading_scope
                if self.at(first + 1)[0] != "SCOPE":
                    break
                name, resolved = self.qualified_name(
                    first, self.paths[index], leading_scope
                )
                if (
                    resolved is not None
                    and self.at(name)[0] == "IDENTIFIER"
                    and self.mentioned(resolved, name)
                    and self.namespace_scope[index]
                    and not self.paths[index]
                ):
                    yield start, (resolved, self.at(name)[1])
                if self.at(name + 1)[1] != ",":
                    break
                first = name + 2

    def has_global_calls(self) -> bool:
        """Whether the program calls ``::f(x)``."""
        return any(
            self.kinds[index] == "SCOPE"
            and self.at(offset - 1)[0] != "IDENTIFIER"
            and self.at(offset + 1)[0] == "IDENTIFIER"
            and self.at(offset + 2)[0] == "LPAREN"
            for offset, index in enumerate(self.significant)
        )

    def mentioned(self, path, offset) -> bool:
        """Whether the namespace ``path``, or one whose names it makes visible, mentions the name at ``offset``.

        A name that got a new text is a member.
        """
        name = self.at(offset)[1]
        return self.significant[offset] in self._renamed or any(
            name in self.mentions.get(used, ())
            for used in (path, *self.used_namespaces(path, offset))
        )

    def used_namespaces(self, scope, offset):
        """The namespaces whose names ``using namespace`` makes visible in ``scope``, also through one another."""
        seen, waiting = set(), list(self.visible_directives(scope, offset))
        while waiting:
            used = waiting.pop()
            if used not in seen:
                seen.add(used)
                waiting += self.visible_directives(used, offset)
        return seen

    def qualified_name(self, offset, scope, leading_scope):
        """The offset of the name behind the qualifiers that start at ``offset``, and the namespace they name."""
        resolved = self.resolve_namespace(
            self.at(offset)[1], scope, leading_scope, offset
        )
        offset += 2
        while resolved is not None:
            kind, value = self.at(offset)
            nested = joined_path(resolved, value)
            if (
                kind != "IDENTIFIER"
                or self.at(offset + 1)[0] != "SCOPE"
                or nested not in self.namespaces
            ):
                break
            resolved = nested
            offset += 2
        return offset, resolved

    def _read_blocks(self) -> None:
        """Read the namespace blocks, aliases and directives, and the names each namespace block mentions."""
        block_paths = {}
        paren_depth = 0
        offset = 0
        previous_index = 0
        while offset < len(self.significant):
            index = self.significant[offset]
            path = next(
                (entry for entry, _ in reversed(self._open) if entry is not None),
                GLOBAL_NAMESPACE,
            )
            at_namespace_scope = paren_depth == 0 and all(
                entry is not None for entry, _ in self._open
            )
            for position in range(previous_index, index + 1):
                self.paths[position] = path
                self.namespace_scope[position] = at_namespace_scope
            previous_index = index + 1
            kind = self.kinds[index]
            if kind == "NAMESPACE":
                if self.at(offset - 1)[1] == "using":
                    self._read_directive(offset, path)
                offset = self._read_head(offset, path, block_paths)
                continue
            if kind == "LBRACE":
                block_path = block_paths.pop(offset, None)
                if block_path is not None:
                    self.namespaces.add(block_path)
                    self.blocks.add(offset)
                self._open.append((block_path, []))
            elif kind == "RBRACE":
                if self._open:
                    for entry in self._open.pop()[1]:
                        entry[2] = offset
            elif kind == "LPAREN":
                paren_depth += 1
            elif kind == "RPAREN" and paren_depth > 0:
                paren_depth -= 1
            elif kind == "IDENTIFIER":
                self._mention(path, self.values[index])
            offset += 1

    def _mention(self, path, name) -> None:
        """Note ``name`` in the namespace ``path`` and in each one around it.

        An inline namespace's members are members of the enclosing one.
        """
        while path:
            self.mentions.setdefault(path, set()).add(name)
            path = parent_path(path)

    def _entry(self, namespace, offset):
        """An entry for ``namespace`` that counts from ``offset`` to the end of the block of a function around it."""
        entry = [namespace, offset, len(self.significant)]
        if self._open and self._open[-1][0] is None:
            self._open[-1][1].append(entry)
        return entry

    def _read_directive(self, offset, path) -> None:
        """Read ``using namespace a::b;``, whose ``namespace`` is at ``offset``."""
        first = offset + 1
        leading_scope = self.at(first)[0] == "SCOPE"
        first += leading_scope
        used = self.resolve_namespace(self.at(first)[1], path, leading_scope, offset)
        while used is not None and self.at(first + 1)[0] == "SCOPE":
            first += 2
            used = joined_path(used, self.at(first)[1])
        if used is not None:
            self.directives.setdefault(path, []).append(self._entry(used, offset))

    def _read_head(self, offset, path, block_paths):
        """Read ``namespace a::b {`` or ``namespace alias = target;`` at ``offset``; return the offset behind it."""
        names, inline = [], set()
        cursor = offset + 1
        while True:
            kind, value = self.at(cursor)
            if kind == "IDENTIFIER":
                names.append(value)
                before = offset - 1 if cursor == offset + 1 else cursor - 1
                if self.at(before)[0] == "INLINE":
                    inline.add(value)
                    self.inline_words.add(self.significant[before])
            elif kind not in {"SCOPE", "INLINE"}:
                break
            cursor += 1
        self._skipped.update(self.significant[offset + 1 : cursor])
        kind, _ = self.at(cursor)
        if kind == "LBRACE":
            block_path = path
            for name in names:
                # A C++17 nested definition also declares each enclosing namespace.
                if block_path != path:
                    self.namespaces.add(block_path)
                outer, block_path = block_path, joined_path(block_path, name)
                if name in inline:
                    entry = [block_path, offset, len(self.significant)]
                    self.directives.setdefault(outer, []).append(entry)
            block_paths[cursor] = block_path
            return cursor
        if kind != "ASSIGN" or len(names) != 1:
            return cursor
        return self._read_alias(names[0], cursor, path)

    def _read_alias(self, name, cursor, path):
        """Read ``= target;`` of an alias ``name`` at ``cursor``, which names the target if that is a user namespace."""
        end = cursor + 1
        leading_scope = self.at(end)[0] == "SCOPE"
        if leading_scope:
            end += 1
        parts = []
        while self.at(end)[0] == "IDENTIFIER":
            parts.append(self.at(end)[1])
            end += 1
            if self.at(end)[0] != "SCOPE":
                break
            end += 1
        self._skipped.update(self.significant[cursor:end])
        if parts:
            target = self.resolve_namespace(parts[0], path, leading_scope, cursor)
            for part in parts[1:]:
                target = joined_path(target, part) if target is not None else None
                if target not in self.namespaces:
                    target = None
            if target is not None:
                self.aliases.setdefault(joined_path(path, name), []).append(
                    self._entry(target, cursor)
                )
        return end
