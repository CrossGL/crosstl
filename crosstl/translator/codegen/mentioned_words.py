"""The words a syntax tree holds, to skip a search of the tree for a name it does not have."""

from __future__ import annotations

import re
from typing import Any

__all__ = ["mentioned_words"]

_WORD = re.compile(r"\w+")


def mentioned_words(root: Any) -> set[str]:
    """Every word of the strings in ``root``: the names in it, and those in types and text kept as strings."""
    words: set[str] = set()
    texts: set[str] = set()
    seen: set[int] = set()
    pending = [root]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            texts.add(node)
        elif isinstance(node, dict):
            pending.extend(node)
            pending.extend(node.values())
        elif isinstance(node, (list, tuple, set)):
            pending.extend(node)
        elif hasattr(node, "__dict__") and id(node) not in seen:
            seen.add(id(node))
            pending.extend(
                value for key, value in vars(node).items() if key != "parent"
            )
    for text in texts:
        words.update(_WORD.findall(text))
    return words
