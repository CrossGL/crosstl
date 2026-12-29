"""``if constexpr`` statements of instantiated Metal templates, reduced to the branch they keep.

A discarded substatement of an instantiated template is not instantiated ([stmt.if]/2). Templates that call themselves
rely on it: ``if constexpr (N > 0) return v[N - 1] + sum<N - 1>(v);`` ends because the call is never made for ``N == 0``.
So the branch is chosen as soon as a template is instantiated, before anything looks for the calls in its body. A
condition that needs more than the instantiated text, such as a member of another structure, is left as written.
"""

import re
from typing import Any, Mapping, Optional

from .constexpr_branches import keep_chosen_constexpr_branches
from .preprocessing.support import MetalTypeTraitError

__all__ = ["with_chosen_constexpr_branches"]

_IF_CONSTEXPR_RE = re.compile(r"\bif\s+constexpr\b")


def with_chosen_constexpr_branches(
    preprocessor: Any, code: str, members: Optional[Mapping[str, str]] = None
) -> str:
    """``code``, an instantiated function or structure, without the substatements ``if constexpr`` discards.

    ``members`` has the constants of the structure that its member functions name.
    """
    if _IF_CONSTEXPR_RE.search(code) is None:
        return code
    constants = None

    def evaluate(start: int, end: int) -> Optional[bool]:
        nonlocal constants
        condition = _with_folded_traits(preprocessor, code[start:end])
        folded, value = preprocessor._evaluate_static_integral_expression(condition)
        if not folded:
            if constants is None:
                constants = preprocessor._collect_local_integral_constant_bindings(
                    code, [(0, len(code))]
                )
            visible = preprocessor._local_integral_constant_bindings_at(
                constants, start
            )
            values = {
                name: text
                for name, text in (members or {}).items()
                if name not in visible
            }
            values.update(
                (name, binding.value)
                for name, binding in visible.items()
                if binding.value is not None
            )
            folded, value = preprocessor._evaluate_static_integral_expression(
                preprocessor._substitute_template_argument_static_constants(
                    condition, values
                )
            )
        return bool(value) if folded and value is not None else None

    return keep_chosen_constexpr_branches(
        code, preprocessor._mask_comments_and_literals(code), evaluate
    )


def _with_folded_traits(preprocessor: Any, condition: str) -> str:
    """``condition`` with ``is_same_v<float, float>`` and its like as ``true`` or ``false``."""
    if "<" not in condition:
        return condition
    prefix = "constant bool condition = "
    try:
        folded = preprocessor._fold_concrete_type_trait_values(f"{prefix}{condition};")
    except MetalTypeTraitError:
        # A type that only the whole source declares: the statement stays, and so do both of its branches.
        return condition
    return folded[len(prefix) : -1] if folded.startswith(prefix) else condition
