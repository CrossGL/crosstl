"""Whether a Metal unit overloads a function template.

Metal and CrossGL output keep templates as they are written. CrossGL has no address spaces in its types and no order
among generic functions, so a call of ``set`` would no longer tell these apart::

    template <typename T> void set(thread T& x);
    template <typename T> void set(device T& x);
    void set(thread int& x);

The templates of such a unit are instantiated first, with C++'s rules, as they are for the other targets.
"""

from __future__ import annotations

import re

from .function_homonyms import _DECLARED, _NO_RETURN_TYPES, _has_body, _head_start
from .struct_homonyms import _Scopes
from .text_scanners import mask_comments_and_literals

__all__ = ["overloads_templates"]


_CALL_OPERATOR = re.compile(r"\boperator\s*\(\s*\)\s*(?=\()")


def overloads_templates(code: str) -> bool:
    """Whether a template in ``code`` shares its scope and name with another function that has a body."""
    if "template" not in code:
        return False
    masked = mask_comments_and_literals(code)
    scopes = _Scopes(masked)
    seen: dict[tuple, bool] = {}
    declared = [
        (match.start("name"), match.end(), match["name"])
        for match in _DECLARED.finditer(masked)
        if match["word"] not in _NO_RETURN_TYPES
    ]
    declared += [
        (match.start(), match.end(), "operator()")
        for match in _CALL_OPERATOR.finditer(masked)
    ]
    for start, end, name in declared:
        if not _has_body(masked, end):
            continue
        head = masked[_head_start(masked, start) : start]
        if "(" in head and head.count("(") != head.count(")"):
            continue  # A parameter of a function.
        frame = scopes.innermost(start)
        is_member = frame is not None and frame.namespace is None
        scope = frame.start if is_member else scopes.namespace_at(start)
        key = (scope, name)
        is_template = bool(re.search(r"\btemplate\s*<", head))
        if key in seen and (is_template or seen[key]):
            return True
        seen[key] = seen.get(key, False) or is_template
    return False
