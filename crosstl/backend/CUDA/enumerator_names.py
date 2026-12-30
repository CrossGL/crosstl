"""Enumerators that CrossGL cannot name where a nested ``enum class`` hides their enumeration.

CrossGL names every enumerator through its enumeration, so ``Low`` of ``enum Mode { Low };`` reads ``Mode::Low``. Where
a block declares ``enum class Mode { Low };``, ``Low`` is still the outer one ([dcl.enum]/11) and ``Mode::Low`` is not.
"""

from __future__ import annotations

__all__ = ["declare_scoped_enumeration", "is_enumeration_hidden"]


def declare_scoped_enumeration(scopes, name, node) -> None:
    """Note in the innermost of ``scopes`` that a function declares ``node``, written as ``name``."""
    if len(scopes) > 1 and getattr(node, "is_scoped", False):
        members = getattr(node, "members", None) or getattr(node, "variants", [])
        scopes[-1][f"enum class {name}"] = frozenset(
            str(member[0] if isinstance(member, tuple) else member.name)
            for member in members
        )


def is_enumeration_hidden(scopes, name) -> bool:
    """Whether the enumerator ``name`` belongs to an enumeration that an ``enum class`` with that enumerator hides."""
    inner = []
    for scope in reversed(scopes):
        inner.append(scope)
        if name in scope:
            enumeration, separator, _enumerator = str(scope[name]).partition("::")
            return bool(separator) and any(
                name in item.get(f"enum class {enumeration}", ()) for item in inner
            )
    return False
