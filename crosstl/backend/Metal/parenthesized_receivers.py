"""Member calls on a parenthesized name, such as ``(*cell).weight()`` and ``(cell).weight()``.

``(*p).m()`` is ``p->m()`` ([expr.ref]) and ``(v).m()`` is ``v.m()`` ([expr.prim.paren]). Struct-method lowering finds a
receiver by the name that starts it, so these spellings are reduced to the plain ones first. Parentheses that follow a
name, a call or a subscript are an argument list (``pick(cell).weight()``) and stay as they are.
"""

import re

__all__ = ["unwrap_parenthesized_receivers"]

_RECEIVER_RE = re.compile(
    r"\(\s*(?P<dereference>\*)?\s*(?P<name>[A-Za-z_]\w*)\s*\)\s*\."
    r"(?=\s*[A-Za-z_]\w*\s*[(<])"
)
_PRECEDING_TOKEN_RE = re.compile(r"([A-Za-z_]\w*|[^\s\w])\s*\Z")
_EXPRESSION_KEYWORDS = frozenset({"return", "else", "do", "case"})


def unwrap_parenthesized_receivers(code: str) -> str:
    """``code`` with each parenthesized receiver name of a member call written without its parentheses."""

    def unwrap(match: re.Match) -> str:
        if match.group("name") == "this":
            return match.group(0)
        before = _PRECEDING_TOKEN_RE.search(
            code, max(0, match.start() - 200), match.start()
        )
        token = before.group(1) if before is not None else ""
        if token in {")", "]", ">"} or (
            re.match(r"\w", token) and token not in _EXPRESSION_KEYWORDS
        ):
            return match.group(0)
        return match.group("name") + ("->" if match.group("dereference") else ".")

    return _RECEIVER_RE.sub(unwrap, code)
