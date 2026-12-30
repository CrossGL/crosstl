"""Resolve qualified struct member type names inside concrete Metal functions.

A concrete function may name a struct through a nested type alias, for example
``thread typename kernel_t::loader_t loader(src, 2);`` where ``kernel_t`` is a
function-local ``using`` alias of a materialized struct and ``loader_t`` is a
type alias declared inside that struct.  The struct-method lowering only reads
plain type names, so such a receiver would not resolve.  This pass rewrites a
qualified name to the concrete struct it denotes when, and only when, every
component resolves through visible aliases and struct-scoped type aliases.
Anything else is left untouched for the existing diagnostics.

The same holds for the owner of a static member call: in
``CTile::frag_t::mma(c, a)`` the prefix ``CTile::frag_t`` names a struct, so
the call becomes ``Frag::mma(c, a)``, which the static-member lowering reads.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .member_vector_widths import vector_width_edits
from .qualified_alias_rules import QualifiedAliasRules

_QUALIFIED_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:typename\s+)?(?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)+"
    r"(?![\w:<(])"
)
# The owner of a qualified call such as ``S::alias_t::f(`` or
# ``S::alias_t::template f<`` (the final component is the member name).
_QUALIFIED_CALL_OWNER_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:typename\s+)?(?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)+"
    r"(?=\s*::\s*(?:template\s+)?[A-Za-z_]\w*\s*[(<])"
)
_ALIAS_DECLARATION_RE = re.compile(
    r"\b(?:using\s+[A-Za-z_]\w*\s*=|typedef\b)[^;{}]*;", re.DOTALL
)


def _qualified_by_owner(structs: Sequence[Any], name: str, scope: str) -> str:
    """``Owner::name`` for the struct ``name`` that a struct declares: a function has to name it that way.

    Where several structures declare one of that name, as instances of a template do, ``scope`` is the one meant.
    """
    chains = []
    for declared in structs:
        if declared.name == name:
            start, end = declared.span
            owners = [
                struct
                for struct in structs
                if struct.body_span[0] <= start and end <= struct.body_span[1]
            ]
            owners.sort(key=lambda struct: struct.body_span[0])
            chains.append([owner.name for owner in owners])
    if len(chains) > 1:
        chains = [owners for owners in chains if owners[-1:] == [scope]]
    return "::".join([*chains[0], name]) if len(chains) == 1 else name


def resolve_qualified_struct_member_types(
    preprocessor: Any,
    code: str,
    structs: Sequence[Any],
    type_aliases: Any,
    excluded_spans: Sequence[tuple[int, int]],
) -> str:
    """Return ``code`` with resolvable qualified struct type names replaced.

    Named Metal vector widths in member parameters and concrete functions
    are resolved alongside the qualified names. For a qualified name,
    only text inside non-template function definitions is considered, comments,
    literals and local ``using``/``typedef`` alias declarations (which the
    alias bindings already resolve) are skipped, and a replacement is made only
    when the qualified name resolves to the name of one of ``structs``.  A qualified name followed
    by ``(`` or ``<`` is a call or template-id and is never rewritten; only the
    owner of a qualified call (everything before its last ``::``) is.
    """
    if "::" not in code or not structs:
        return code
    replacements = vector_width_edits(
        preprocessor, code, structs, type_aliases, excluded_spans
    )
    struct_names = {struct.name for struct in structs}
    if not any(struct.type_aliases for struct in structs):
        return preprocessor._apply_text_replacements(code, replacements)
    ignored = preprocessor._find_comment_and_literal_spans(code)
    rules = QualifiedAliasRules(preprocessor, structs)
    for function in preprocessor._find_non_template_function_definitions(
        code, list(excluded_spans)
    ):
        body_start, body_end = function.span[0], function.body_span[1]
        alias_spans = [
            alias.span()
            for alias in _ALIAS_DECLARATION_RE.finditer(code, body_start, body_end)
        ]
        # A call owner wins over a name that starts at the same offset, such
        # as ``S::alias_t::template`` before ``f<T>(``.
        matches = sorted(
            [
                *(
                    (match.start(), 0, match)
                    for match in _QUALIFIED_CALL_OWNER_RE.finditer(
                        code, body_start, body_end
                    )
                ),
                *(
                    (match.start(), 1, match)
                    for match in _QUALIFIED_NAME_RE.finditer(code, body_start, body_end)
                ),
            ],
            key=lambda item: item[:2],
        )
        covered_end = -1
        for _start, _kind, match in matches:
            if match.start() < covered_end:
                continue
            covered_end = match.end()
            if preprocessor._containing_span(match.start(), ignored) is not None:
                continue
            if preprocessor._containing_span(match.start(), alias_spans) is not None:
                continue
            text = match.group(0)
            qualified = re.sub(r"^typename\s+", "", text)
            resolved = preprocessor._resolve_type_aliases_at(
                qualified, type_aliases, match.start()
            )
            resolved = preprocessor._canonicalize_qualified_struct_type_aliases(
                resolved, structs, rules
            )
            resolved = preprocessor._normalize_template_argument_text(resolved)
            if resolved in struct_names:
                scope = preprocessor._resolve_type_aliases_at(
                    "".join(qualified.split()).rpartition("::")[0],
                    type_aliases,
                    match.start(),
                )
                resolved = _qualified_by_owner(structs, resolved, scope)
                if resolved != "".join(qualified.split()):
                    replacements.append((match.start(), match.end(), resolved))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
