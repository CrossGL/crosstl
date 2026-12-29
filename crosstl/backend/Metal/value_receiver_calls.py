"""Members called on a value that import does not type from the text: ``f(x).weight()``, ``(a + b)[1]``, ``auto y``.

Member functions become free functions before the source is parsed, and calls are rewritten where the text names the
receiver's structure. The code generator, which knows the types of expressions, rewrites the rest
(``generate_value_receiver_method_call`` and :func:`subscript_operator_node`). Their functions therefore must not
count as unused before that.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from .MetalAst import MethodCallNode
from .subscript_operators import SUBSCRIPT_METHOD, VALUE_SUBSCRIPT_RE

__all__ = [
    "ValueMemberNames",
    "deduces_receiver_type",
    "functions_called_on_values",
    "subscript_operator_node",
]

_MEMBER_CALL_RE = re.compile(r"(?:\.|->)\s*([A-Za-z_]\w*)\s*\(")
_AUTO_RE = re.compile(r"(?:(?:const|constexpr|thread)\s+)*auto(?:\s+const)?\s*&?\s*\Z")


def deduces_receiver_type(declaration: Any) -> bool:
    """Whether ``declaration`` is that of a value whose type is deduced: ``auto``, or a reference to one."""
    return (
        declaration is not None
        and _AUTO_RE.match(declaration.raw_type_text.strip()) is not None
    )


class ValueMemberNames:
    """Index one pass's lowered function names by the member a receiver can call."""

    def __init__(self, names: Iterable[str]):
        self._names = names
        self._by_member: dict[str, list[tuple[int, str]]] | None = None

    def matching(self, members: set[str]) -> list[str]:
        if self._by_member is None:
            self._by_member = {}
            for index, name in enumerate(self._names):
                _, separator, suffix = name.partition("__")
                if separator:
                    self._by_member.setdefault(suffix.lstrip("_"), []).append(
                        (index, name)
                    )
        # Reachability visits functions in the order of the supplied names.
        matches = sorted(
            entry for member in members for entry in self._by_member.get(member, ())
        )
        return [name for _, name in matches]


def functions_called_on_values(
    source: str, names: Iterable[str] | ValueMemberNames
) -> list[str]:
    """The lowered member functions among ``names`` that a call on some value in ``source`` can mean."""
    members = set(_MEMBER_CALL_RE.findall(source))
    if VALUE_SUBSCRIPT_RE.search(source):
        members.add(SUBSCRIPT_METHOD)
    if not members:
        return []
    if not isinstance(names, ValueMemberNames):
        names = ValueMemberNames(names)
    return names.matching(members)


def subscript_operator_node(codegen: Any, expression: Any) -> Any:
    """The member call that ``value[i]`` means, or ``None``."""
    functions = codegen.user_function_overloads_by_name
    if not functions or not _names_subscript_operator(codegen, functions):
        return None
    try:
        owner = codegen.expression_metal_type(expression.array)
    except ValueError:
        return None
    if owner is None or codegen.metal_pointer_pointee_type_once(owner) is not None:
        return None
    owner = codegen.normalized_metal_type(codegen.resolve_type_alias(owner))
    if f"{owner}__{SUBSCRIPT_METHOD}" not in functions:
        return None
    return MethodCallNode(expression.array, SUBSCRIPT_METHOD, [expression.index])


def _names_subscript_operator(codegen: Any, functions: dict[str, Any]) -> bool:
    known = getattr(codegen, "_subscript_operator_program", None)
    if known is None or known[0] is not functions or known[1] != len(functions):
        found = any(name.endswith(f"__{SUBSCRIPT_METHOD}") for name in functions)
        known = codegen._subscript_operator_program = functions, len(functions), found
    return known[2]
