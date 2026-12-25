"""Function templates that call a template with a value parameter.

::

    template <int N, typename T> T scale(T x) { return x * T(N); }
    template <typename T> T twice(T x) { return scale<2>(x); }

CrossGL's generic functions have type parameters only, so ``scale`` exists once for each value and element type. Which
element types those are is known only for the instances of ``twice`` ([temp.inst]/4). The constrained call pass
therefore instantiates ``twice`` at the types that each reached call deduces, and the call of ``scale`` in the instance
names concrete types.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["value_argument_caller_names"]

_EXPLICIT_CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*<")


def value_argument_caller_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` with type parameters only that call one with a value parameter."""

    with_values = {
        template.name for template in templates if template.template_parameter_types
    }
    if not with_values:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    return {
        template.name
        for template in templates
        if not template.template_parameter_types
        and any(
            match.group(1) in with_values
            for match in _EXPLICIT_CALL_RE.finditer(
                masked, template.body_start, template.span[1]
            )
        )
    }
