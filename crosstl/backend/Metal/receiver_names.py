"""Member functions that name a parameter or a local ``self``.

A member function becomes a free function whose first parameter, the object, is called ``self``. A name of the source
that is spelled the same gets another one, which has the same length so that positions in the text stay valid.
"""

import re
from typing import Any, List, Sequence, Tuple

__all__ = ["rename_receiver_homonyms"]

_SELF_RE = re.compile(r"(?<![\w.])(?<!->)self\b")
_FREE_NAMES = ("sel_", "slf_", "me__", "own_", "arg_")


def rename_receiver_homonyms(
    preprocessor: Any, code: str, structs: Sequence[Any]
) -> str:
    """``code`` with every parameter and local called ``self`` of a non-static member function renamed."""
    if _SELF_RE.search(code) is None:
        return code
    edits: List[Tuple[int, int, str]] = []
    ignored = None
    for struct in structs:
        for method in [*struct.methods, *struct.template_methods]:
            if method.is_static or not (
                "self" in method.parameter_names
                or _SELF_RE.search(method.body)
                and "self" in preprocessor._local_variable_names(method.body)
            ):
                continue
            start, end = method.span
            text = code[start:end]
            name = next(name for name in _FREE_NAMES if name not in text)
            if ignored is None:
                ignored = preprocessor._find_comment_and_literal_spans(code)
            edits.extend(
                (match.start(), match.end(), name)
                for match in _SELF_RE.finditer(code, start, end)
                if preprocessor._containing_span(match.start(), ignored) is None
            )
    return preprocessor._apply_text_replacements(code, edits) if edits else code
