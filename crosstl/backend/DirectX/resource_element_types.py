"""Plain names for ``vector<T, N>`` and ``matrix<T, R, C>`` elements of HLSL resource types.

``RWStructuredBuffer<vector<uint64_t, 4> >`` declares the same resource as ``RWStructuredBuffer<uint64_t4>``. The
converter reads an element's scalar, width and layout from its plain name, so the template spelling is replaced once,
before any declaration is converted.
"""

from __future__ import annotations

import re

from ..common_ast import StructNode
from .namespaces import TYPE_FIELDS
from .struct_methods import walk

__all__ = ["HLSLResourceElementTypeMixin"]

_SCALARS = frozenset(
    "bool int uint dword half float double min16float min10float min16int min12int min16uint "
    "int16_t uint16_t int32_t uint32_t int64_t uint64_t float16_t float32_t float64_t".split()
)
_ELEMENT = re.compile(r"\b(vector|matrix)\s*<([^<>]*)>")
_GENERIC = re.compile(r"\s*(\w+)\s*<(.*)>\s*", re.S)


def _children(node):
    return [
        value
        for name, value in vars(node).items()
        if name not in ("parent", "source_location", "type_aliases")
    ]


class HLSLResourceElementTypeMixin:
    """The resource element pass of ``HLSLToCrossGLConverter``."""

    def name_resource_element_types(self, ast):
        """Replace vector and matrix templates inside the resource types of ``ast`` by their plain names."""
        # An extent can name a constant.
        self.integer_constant_values = self.collect_integer_constant_values(ast)
        aliases = {
            alias.name: str(getattr(alias, "alias_type", None) or alias.original_type)
            for alias in getattr(ast, "typedefs", None) or []
        }
        structs = {
            struct.name
            for struct in getattr(ast, "structs", None) or []
            if isinstance(struct, StructNode)
        }

        def plain_name(match):
            base, text = match.groups()
            scalar, *extents = (part.strip() for part in text.split(","))
            for _ in aliases:
                if scalar not in aliases:
                    break
                scalar = aliases[scalar]
            if scalar not in _SCALARS:
                return match.group(0)
            ranks = 1 if base == "vector" else 2
            extents = (extents + ["4"] * ranks)[: max(ranks, len(extents))]
            sizes = [self.parse_template_dimension(extent) for extent in extents]
            if len(sizes) != ranks or any(
                size is None or not 1 <= size <= 4 for size in sizes
            ):
                return match.group(0)
            return scalar + "x".join(map(str, sizes))

        for node in walk(ast, _children):
            for field in (*TYPE_FIELDS, "original_type"):
                spelling = getattr(node, field, None)
                if not isinstance(spelling, str):
                    continue
                generic = _GENERIC.fullmatch(spelling)
                if generic is None or generic.group(1) in structs:
                    continue
                if generic.group(1) in ("vector", "matrix"):
                    continue
                start, end = generic.span(2)
                element = _ELEMENT.sub(plain_name, spelling[start:end])
                if element != spelling[start:end]:
                    setattr(node, field, spelling[:start] + element + spelling[end:])
