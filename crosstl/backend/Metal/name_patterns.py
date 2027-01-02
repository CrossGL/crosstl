"""Regular expressions that match one of many names.

The passes of the Metal importer look for the names a program declares: its templates, its structures, its functions.
Written as ``a|b|c``, the expression tries every name at every position of the text, so a program with thousands of
materialized kernels needs time in the product of its length and its number of names. :func:`any_name` writes the
names as a prefix tree instead: ``add_float|add_half|sub`` becomes ``(?:add_(?:float|half)|sub)``, which gives up at
the first character that no name continues with.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterable

__all__ = ["TYPEDEF_PREFIX", "USING_PREFIX", "any_name", "identifier_branches"]

# A leading boundary makes re test each offset of a large source. Start with
# the literal so it can skip to the keyword, then check where the word began.
TYPEDEF_PREFIX = r"typedef(?<=\btypedef)"
USING_PREFIX = r"using(?<=\busing)"

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*", re.ASCII)
# The regular expression compiler recurses into nested groups, so a deeper branch lists the rest of its names.
_DEEPEST_GROUP = 24


def any_name(names: Iterable[str]) -> str:
    """An expression that matches one of ``names``, the longest first; what follows it must end an identifier.

    Names that are not plain identifiers (``lib::add``) are listed in the given order.
    """

    ordered = tuple(dict.fromkeys(names))
    if len(ordered) < 2 or not all(_IDENTIFIER.fullmatch(name) for name in ordered):
        return "|".join(re.escape(name) for name in ordered)
    return _prefix_tree(tuple(sorted(ordered)))


@lru_cache(maxsize=128)
def _prefix_tree(names: tuple[str, ...]) -> str:
    return _expression(_tree(names), 0)


def identifier_branches(names: Iterable[str]) -> str:
    """Alternatives for whole identifiers. The caller supplies nonempty names made of word characters."""
    # A literal at the start of *each* branch lets re skip to the next
    # possible initial. Check the left boundary one character back after
    # consuming that initial, even on a scan that starts inside a word.
    return "|".join(
        rf"{initial}(?<=\b.){_expression(tail, 1)}\b"
        for initial, tail in _tree(names).items()
    )


def _tree(names: Iterable[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for name in names:
        node = root
        for character in name:
            node = node.setdefault(character, {})
        # The empty key says that a name ends here.
        node[""] = None
    return root


def _expression(node: dict[str, Any], depth: int) -> str:
    if depth == _DEEPEST_GROUP:
        return f"(?:{'|'.join(sorted(_suffixes(node), key=len, reverse=True))})"
    branches = []
    for character, following in node.items():
        if following is None:
            continue
        text = character
        while len(following) == 1 and "" not in following:
            ((character, following),) = following.items()
            text += character
        branches.append(
            text
            if following.keys() == {""}
            else text + _expression(following, depth + 1)
        )
    if not branches:
        return ""
    # A group also keeps the alternatives apart from the expression around them.
    group = f"(?:{'|'.join(branches)})"
    return f"{group}?" if "" in node else group


def _suffixes(node: dict[str, Any]) -> list[str]:
    found = []
    pending = [("", node)]
    while pending:
        prefix, current = pending.pop()
        for character, following in current.items():
            if following is None:
                found.append(prefix)
            else:
                pending.append((prefix + character, following))
    return found
