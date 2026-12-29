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
from typing import Any

__all__ = [
    "name_elided_static_members",
    "named_structure",
    "record_elided_static_member",
]

_USE_RE = re.compile(
    r"(?<![\w.:>])(?:::\s*)?(?P<owner>[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*::\s*(?P<member>[A-Za-z_]\w*)\b(?!\s*[(<:])"
)


def record_elided_static_member(
    preprocessor: Any, owner: str, member: Any, value: str, named: bool
) -> None:
    """Remember that ``owner::member`` was ``value``, or, when ``named``, the constant called ``value``."""

    preprocessor._elided_static_members[(owner, member.name)] = (member, value, named)


def named_structure(
    preprocessor: Any, structures: dict[str, Any], use: re.Match[str]
) -> Any:
    """The structure whose member ``use`` names, also ``Row::kSize`` with ``typedef Tile_float_2 Row;``."""

    owner = re.sub(r"\s*::\s*", "::", use.group("owner"))
    return structures.get(owner) or structures.get(
        preprocessor._resolve_struct_type_alias_at(
            preprocessor._source_type_alias_bindings, owner, use.start()
        )
    )


def name_elided_static_members(preprocessor: Any, code: str) -> str:
    """``code`` with each concrete use of a removed static data member replaced by what the member was."""

    elided = preprocessor._elided_static_members
    if not elided or "::" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    template_spans = preprocessor._find_template_declaration_spans(code)
    aliases = None
    members = {member for _owner, member in elided}
    replacements = []
    for match in _USE_RE.finditer(masked):
        if match.group("member") not in members:
            continue
        owner = re.sub(r"\s+", "", match.group("owner"))
        found = elided.get((owner, match.group("member")))
        if found is None:
            # ``typedef Tile_float_2 Row;`` makes ``Row::kSize`` a member of the tile.
            if aliases is None:
                aliases = preprocessor._collect_local_type_alias_bindings(
                    code, [(0, len(code))], skip_spans=template_spans
                )
            owner = preprocessor._resolve_struct_type_alias_at(
                aliases, owner, match.start()
            )
            found = elided.get((owner, match.group("member")))
        if (
            found is None
            or preprocessor._containing_span(match.start(), template_spans) is not None
        ):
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
