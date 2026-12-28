"""Metal's matrix types written through their template, ``matrix<float, 3, 2>``.

``float3x2`` is an alias of ``matrix<float, 3, 2>`` (MSL 2.3), and ``matrix<T, 3>`` has as many rows as columns. The
importer maps the alias, so :func:`spell_matrix_templates` writes it for each such type of concrete arguments, both in the
source and in the bodies that templates are instantiated to. A function template that names ``matrix<T, 3, 2>`` at its own
parameters is a carrier (local_aggregate_carriers.py): only its instantiations have such an alias.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["spell_matrix_templates"]

_MATRIX_RE = re.compile(
    r"(?<![\w.:])(?<!->)(?:(?:::\s*)?metal\s*::\s*)?matrix\s*<\s*(?P<element>float|half)\s*,"
    r"\s*(?P<columns>[2-4])\s*(?:,\s*(?P<rows>[2-4])\s*)?>"
)
_DECLARATION_RE = re.compile(r"\b(?:struct|class|union|using)\s+matrix\b")


def spell_matrix_templates(preprocessor: Any, code: str) -> str:
    """``code`` with ``float3x2`` for ``matrix<float, 3, 2>``, unless it declares a ``matrix`` of its own."""

    if "matrix" not in code or not _MATRIX_RE.search(code):
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    if _DECLARATION_RE.search(masked):
        return code
    return preprocessor._apply_text_replacements(
        code,
        [
            (
                *match.span(),
                f"{match['element']}{match['columns']}x{match['rows'] or match['columns']}",
            )
            for match in _MATRIX_RE.finditer(masked)
        ],
    )
