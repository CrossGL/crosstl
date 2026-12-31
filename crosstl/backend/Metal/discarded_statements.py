"""Statements that ``if constexpr`` discards in an instantiated function.

::

    template <int start, int stop> void clear(device float* out) {
      if constexpr (start < stop) {
        out[start] = 0;
        clear<start + 1, stop>(out);
      }
    }

A discarded statement is not instantiated ([stmt.if]/2), so ``clear<4, 4>`` does not ask for ``clear<5, 4>``. The search
for template calls reads every call in the text, so the statement is taken out as soon as the condition is a constant.
A condition that names a member of one of the program's own structures is decided later.
"""

from __future__ import annotations

import re
from typing import Any

from .constexpr_branches import discarded_constexpr_branch_spans

__all__ = ["without_discarded_statements"]

_IF_CONSTEXPR = re.compile(r"\bif\s+constexpr\s*\(")


def without_discarded_statements(preprocessor: Any, code: str) -> str:
    """``code``, the text of an instantiated function, with ``{}`` for each statement that it discards."""
    if _IF_CONSTEXPR.search(code) is None:
        return code
    whole = [(0, len(code))]
    aliases = preprocessor._collect_local_type_alias_bindings(code, whole)
    constants = preprocessor._collect_local_integral_constant_bindings(
        code, whole, aliases, preprocessor._active_static_constexpr_functions
    )

    def evaluate(start: int, end: int) -> bool | None:
        visible = preprocessor._local_integral_constant_bindings_at(constants, start)
        condition = preprocessor._substitute_template_argument_static_constants(
            preprocessor._fold_initializer_type_traits(code[start:end], aliases, start),
            {
                name: binding.value
                for name, binding in visible.items()
                if binding.value is not None
            },
        )
        folded, value = preprocessor._evaluate_static_integral_expression(condition)
        return bool(value) if folded and value is not None else None

    spans = discarded_constexpr_branch_spans(
        preprocessor._mask_comments_and_literals(code), whole, evaluate
    )
    for start, end in reversed(spans):
        code = f"{code[:start]}{{}}{code[end:]}"
    return code
