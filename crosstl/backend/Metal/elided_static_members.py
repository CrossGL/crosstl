"""Static data members read by functions that were instantiated after the members were folded.

::

    template <typename T> struct Sum { static constexpr constant T init = 0; T operator()(T a, T b) { return a + b; } };

    template <typename Op, typename T> T scan(Op op, T x) { return op(x, simd_shuffle_and_fill_up(x, Op::init, 1)); }

Member lowering replaces the uses of ``Sum_float::init`` it finds by the value and removes the member, since CrossGL
structures hold data only. ``scan(op, x)`` in a template that is instantiated later names the member again. The value of
each removed member is recorded, and ``name_elided_static_members`` writes it for such a use.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable, Iterator
from typing import Any

__all__ = [
    "has_dependent_member",
    "name_elided_static_members",
    "record_elided_static_member",
    "static_member_owners",
]

_USE_RE = re.compile(
    r"(?<![\w.:>])(?:::\s*)?(?P<owner>[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*::\s*(?P<member>[A-Za-z_]\w*)\b(?!\s*[(<:])"
)


def has_dependent_member(preprocessor: Any, struct: Any, member: Any) -> bool:
    """Keep constants still needed to declare or initialize another member."""

    for other in struct.data_members:
        if other is member:
            continue
        # Lifting an array out of its structure still needs the original
        # extent, even when all qualified uses of the constant were folded.
        for expression in (other.array_suffix, other.default):
            if expression and preprocessor._static_initializer_dependencies(
                expression, [member.name]
            ):
                return True
    return False


def record_elided_static_member(
    preprocessor: Any, owner: str, member: Any, value: str, named: bool
) -> None:
    """Remember that ``owner::member`` was ``value``, or, when ``named``, the constant called ``value``."""

    preprocessor._elided_static_members[(owner, member.name)] = (member, value, named)


def static_member_owners(
    preprocessor: Any,
    code: str,
    uses: Iterable[re.Match[str]],
    members: Container[str],
    ignored_spans: list[tuple[int, int]],
) -> Iterator[tuple[re.Match[str], str]]:
    """Resolve qualified uses against the same source that supplied their offsets."""

    aliases = None
    for use in uses:
        if (
            use.group("member") not in members
            or preprocessor._containing_span(use.start(), ignored_spans) is not None
        ):
            continue
        # Moving methods out of structures shifts later alias declarations and
        # scopes. An offset in the rewritten code can land in a different kernel
        # in the original source, where the same alias names another type.
        if aliases is None:
            aliases = preprocessor._collect_local_type_alias_bindings(
                code,
                [(0, len(code))],
                skip_spans=preprocessor._find_template_declaration_spans(code),
            )
        owner = re.sub(r"\s+", "", use.group("owner"))
        resolved = preprocessor._resolve_struct_type_alias_at(
            aliases, owner, use.start()
        )
        yield use, resolved or owner


def name_elided_static_members(preprocessor: Any, code: str) -> str:
    """``code`` with each concrete use of a removed static data member replaced by what the member was."""

    elided = preprocessor._elided_static_members
    if not elided or "::" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    template_spans = preprocessor._find_template_declaration_spans(code)
    members = {member for _owner, member in elided}
    replacements = []
    for match, owner in static_member_owners(
        preprocessor, code, _USE_RE.finditer(masked), members, template_spans
    ):
        found = elided.get((owner, match.group("member")))
        if found is None:
            continue
        member, value, named = found
        replacements.append(
            (
                *match.span(),
                (
                    value
                    if named
                    else preprocessor._typed_static_initializer_reference(
                        value, member, masked, match.span()
                    )
                ),
            )
        )
    return preprocessor._apply_text_replacements(code, replacements)
