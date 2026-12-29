"""Sizes of the structures that C-style Metal headers declare, for ``sizeof`` in constant expressions.

Quantized model formats describe their blocks with typedef names and unnamed members, and check each one::

    typedef struct {
        union {
            struct { half d; half m; };
            half2 dm;
        };
        uint8_t qs[16];
    } block_q4_1;
    static_assert(sizeof(block_q4_1) == 2 * sizeof(half) + 16, "wrong block size");

A definition's members are normally read once for all purposes, which keeps neither the shape of a nested aggregate
nor a definition that only a typedef names. ``aggregate_body_layout`` reads the declarations of such a body again, for
their layout alone: members are placed in order at the next multiple of their alignment, a union takes its largest
member, and the size is rounded up to the largest alignment (MSL 4, section 2; [class.mem], [class.union]).

Bit-fields share the units that :mod:`.bit_field_members` counts. An enumeration is as large as its underlying type.

A body that holds anything else, such as a function, an ``alignas``, a pointer or a static member, has no layout here,
so its size stays unresolved.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Callable, Iterator

from .bit_field_members import BitFieldUnits
from .enum_declarations import ENUM
from .trait_operand_types import typedef_aggregate_bodies

__all__ = [
    "aggregate_body_layout",
    "layout_struct_definitions",
    "with_constant_extents",
    "without_functions",
]

Layout = tuple[int, int]

_NESTED_RE = re.compile(r"(?P<kind>struct|union)\b\s*(?P<name>[A-Za-z_]\w*)?\s*\{")
_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_DECLARATOR_RE = re.compile(r"[A-Za-z_]\w*\s*(?P<extents>(?:\[[^\[\]]+\]\s*)*)")
_MEMBER_RE = re.compile(
    r"(?P<type>(?:const\s+|volatile\s+)*[A-Za-z_][\w:]*(?:\s*<[^;<>]*>|(?:\s+(?:char|short|int|long))*))"
    r"\s*(?P<declarators>(?:(?<!\w)[A-Za-z_]|:(?!:)).*)",
    re.DOTALL,
)
_BIT_FIELD_RE = re.compile(r"(?:[A-Za-z_]\w*)?\s*:(?!:)\s*(?P<width>.+)", re.DOTALL)
_EXTENT_RE = re.compile(r"\[[^\[\]]*\]|(?<!:):(?!:)[^;,:]*")
_OTHER_DECLARATIONS = frozenset(
    {
        "class",
        "constant",
        "constexpr",
        "device",
        "enum",
        "friend",
        "private",
        "protected",
        "public",
        "static",
        "template",
        "thread",
        "threadgroup",
        "typedef",
        "using",
    }
)


def _aligned(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def _array_layout(pre: Any, element: Layout, extents: str) -> Layout | None:
    values = pre._concrete_array_extents(extents.strip())
    if values is None:
        return None
    size, alignment = element
    for extent in values:
        size = _aligned(size, alignment) * extent
    return size, alignment


def _declared_layouts(
    pre: Any, declarators: str, element: Layout, units: BitFieldUnits
) -> Iterator[Layout | None]:
    for declarator in pre._split_top_level_commas(declarators):
        field = _BIT_FIELD_RE.fullmatch(declarator.strip())
        if field is not None:
            folded, bits = pre._evaluate_static_integral_expression(field["width"])
            starts = units.add(element[0], bits if folded else None)
            if starts is not False:
                yield element if starts else None
            continue
        match = _DECLARATOR_RE.fullmatch(declarator.strip())
        known = match is not None and units.end(element[1])
        yield _array_layout(pre, element, match["extents"]) if known else None


def _member_layouts(
    pre: Any, body: str, type_layout: Callable[[str], Layout | None]
) -> Iterator[Layout | None]:
    """The layout of each member in order, or ``None`` for a declaration that isn't a plain member."""
    nested: dict[str, Layout | None] = {}
    units = BitFieldUnits()
    position = 0
    while body[position:].strip():
        position += len(body[position:]) - len(body[position:].lstrip())
        if body[position] == ";":
            position += 1
            continue
        aggregate = _NESTED_RE.match(body, position)
        start = position
        if aggregate is not None:
            closing = pre._find_matching_brace(body, aggregate.end() - 1)
            if closing is None:
                yield None
                return
            start = closing
        end = body.find(";", start)
        if end == -1:
            yield None
            return
        declaration = body[start:end].strip()
        position = end + 1
        if aggregate is not None:
            layout = aggregate_body_layout(
                pre,
                aggregate["kind"],
                body[aggregate.end() : start - 1],
                lambda name: nested[name] if name in nested else type_layout(name),
            )
            if aggregate["name"]:
                nested[aggregate["name"]] = layout
            if not declaration:
                if not aggregate["name"]:
                    yield layout if layout and units.end(layout[1]) else None
                continue
        else:
            member = _MEMBER_RE.fullmatch(declaration)
            if member is None or _OTHER_DECLARATIONS & set(declaration.split()):
                yield None
                return
            name = re.sub(r"\b(?:const|volatile)\s+", "", member["type"]).strip()
            layout = nested[name] if name in nested else type_layout(name)
            declaration = member["declarators"]
        if layout is None:
            yield None
            return
        yield from _declared_layouts(pre, declaration, layout, units)


def aggregate_body_layout(
    pre: Any, kind: str, body: str, type_layout: Callable[[str], Layout | None]
) -> Layout | None:
    """The size and alignment of a ``struct`` or ``union`` with this body, or ``None`` when it isn't known."""
    size, alignment = 0, 1
    for layout in _member_layouts(pre, _COMMENT_RE.sub(" ", body), type_layout):
        if layout is None:
            return None
        member_size, member_alignment = layout
        if kind == "union":
            size = max(size, member_size)
        else:
            size = _aligned(size, member_alignment) + member_size
        alignment = max(alignment, member_alignment)
        if size > pre._MAX_CONCRETE_AGGREGATE_SIZE:
            return None
    # An empty structure is one byte, as in C++.
    return (_aligned(size, alignment), alignment) if size else (1, 1)


def layout_struct_definitions(pre: Any, code: str) -> list[Any]:
    """The concrete structures of ``code``, the ones that only a typedef names and the enumerations, for their layout."""
    from .preprocessing.support import _MetalStructDefinition

    definitions = list(pre._find_concrete_struct_definitions(code))
    names = {definition.name for definition in definitions}
    ignored = sorted(
        [
            *pre._find_template_declaration_spans(code),
            *pre._find_comment_and_literal_spans(code),
        ]
    )
    namespaces = pre._find_namespace_spans(code)

    def define(kind, name, span, layout_text):
        namespace = pre._namespace_at(namespaces, span[0])
        definitions.append(
            _MetalStructDefinition(
                name=name,
                span=span,
                body_span=span,
                data_member_names=set(),
                methods=[],
                has_operator_call=False,
                qualified_name=f"{namespace}::{name}" if namespace else name,
                aggregate_kind=kind,
                layout_supported=False,
                layout_text=layout_text,
            )
        )

    for kind, span, name in typedef_aggregate_bodies(
        code,
        lambda text, start: pre._find_matching_delimiter(text, start, "{", "}"),
        lambda position: pre._containing_span(position, ignored) is not None,
    ):
        if name in names:
            continue
        define(kind, name, span, code[span[0] : span[1]])
    for enum in ENUM.finditer(code):
        if enum["name"] and pre._containing_span(enum.start(), ignored) is None:
            define("enum", enum["name"], enum.span(), (enum["type"] or ":int")[1:])
    return definitions


def with_constant_extents(
    pre: Any, definitions: list[Any], constants: Any
) -> list[Any]:
    """``definitions`` with the values of ``constants`` in the extents and widths of their members."""

    def resolved(definition):
        text = definition.layout_text
        extents = [text, *(member.array_suffix for member in definition.data_members)]
        if definition.aggregate_kind == "enum" or not any(
            re.search(r"[A-Za-z_]", extent)
            for part in extents
            for extent in _EXTENT_RE.findall(part or "")
        ):
            return definition
        bindings = pre._local_integral_constant_bindings_at(
            constants, definition.span[0]
        )
        values = {
            name: binding.value
            for name, binding in bindings.items()
            if binding.value is not None
        }

        def substitute(part):
            return _EXTENT_RE.sub(
                lambda extent: pre._substitute_template_argument_static_constants(
                    extent[0], values
                ),
                part,
            )

        return replace(
            definition,
            layout_text=substitute(text),
            data_members=[
                replace(member, array_suffix=substitute(member.array_suffix or ""))
                for member in definition.data_members
            ],
        )

    return (
        [resolved(definition) for definition in definitions]
        if constants
        else definitions
    )


def without_functions(body: str, start: int, functions: list[Any]) -> str:
    """The text ``body``, which begins at ``start``, without its member ``functions``."""
    for first, last in sorted((function.span for function in functions), reverse=True):
        body = f"{body[: first - start]};{body[last - start :]}"
    return body
