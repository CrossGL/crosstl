"""The parts of a C++ type as CUDA and HIP programs spell it: ``short const&`` and ``const short &`` are one type."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

__all__ = ["TypeSpelling", "composite_pointer", "type_spelling"]

_QUALIFIERS = frozenset({"const", "volatile"})
_EXTENTS = re.compile(r"(?:\s*\[[^\[\]]*\])*$")
_OPEN, _CLOSE = "<([{", ">)]}"


@dataclass(frozen=True)
class TypeSpelling:
    """``const short * const &``: the qualified name, the qualifiers of each pointer, and the kind of reference."""

    name: str
    qualifiers: frozenset = frozenset()
    pointers: tuple = ()
    reference: str = ""
    # The lengths of an array, whose element has the parts above.
    extents: tuple = ()

    def __str__(self):
        parts = [*sorted(self.qualifiers), self.name]
        for qualifiers in self.pointers:
            parts += ["*", *sorted(qualifiers)]
        parts += [self.reference] if self.reference else []
        return " ".join(parts) + "".join(f"[{extent}]" for extent in self.extents)

    @property
    def outer(self):
        """The qualifiers of the object itself: those of the last pointer, or of the name."""
        return self.pointers[-1] if self.pointers else self.qualifiers

    def with_outer(self, qualifiers):
        qualifiers = frozenset(qualifiers)
        if self.pointers:
            return replace(self, pointers=(*self.pointers[:-1], qualifiers))
        return replace(self, qualifiers=qualifiers)

    def referred(self, reference):
        """A ``reference`` to this type; one to a reference is one reference ([dcl.ref]p6)."""
        kinds = {self.reference, reference} - {""}
        return replace(self, reference="&" if "&" in kinds else "".join(kinds))

    def pointer(self):
        """A pointer to this type."""
        return replace(self, pointers=(*self.pointers, frozenset()), reference="")

    def pointee(self):
        """The type of an element of this array, or of what this pointer points to, or ``None``."""
        if self.extents:
            return replace(self, extents=self.extents[1:], reference="")
        if self.pointers:
            return replace(self, pointers=self.pointers[:-1], reference="")
        return None

    @property
    def is_pointer(self):
        return bool(self.pointers) and not (self.reference or self.extents)

    def decayed(self):
        """The type of a parameter that takes this type by value ([meta.trans.other])."""
        if self.extents:
            return self.pointee().pointer()
        return self.plain().with_outer(())

    def plain(self):
        """The object type, without a reference."""
        return replace(self, reference="")


def composite_pointer(left, right, same):
    """The type that the pointers ``left`` and ``right`` are both converted to ([expr.type]p4), or ``None``.

    ``same(name, other)`` tells whether two names are those of one type. The compilers do not agree on pointers to
    pointers where neither side has the type already: for ``short**`` and ``const short**``, HIP Clang takes
    ``const short* const*`` and NVCC ``const short**``. There is no answer for these.
    """
    for one, other in ((left, right), (right, left)):
        if one.name == "void" and len(one.pointers) == 1:
            inner = other.pointee()
            return replace(one, qualifiers=one.qualifiers | inner.outer).with_outer(())
    if not same(left.name, right.name) or len(left.pointers) != len(right.pointers):
        return None
    levels, fixed = [], False
    # From the object that they point to in the end up to what they point to themselves.
    for one, other in zip(
        (left.qualifiers, *left.pointers[:-1]), (right.qualifiers, *right.pointers[:-1])
    ):
        levels.append(one | other | ({"const"} if fixed else frozenset()))
        fixed = fixed or one != other
    if len(levels) > 1 and not any(
        tuple(levels) == (item.qualifiers, *item.pointers[:-1])
        for item in (left, right)
    ):
        return None
    return replace(
        left, qualifiers=levels[0], pointers=(*levels[1:], frozenset()), reference=""
    )


def _tokens(text):
    """The words and the ``*``, ``&`` and ``&&`` of ``text``; an argument list belongs to the word before it."""
    tokens, depth, start = [], 0, None
    for match in re.finditer(r"&&|[*&<>()\[\]{}]|\s+|[^\s*&<>()\[\]{}]+", text):
        token = match[0]
        if token in _OPEN:
            depth += 1
        elif token in _CLOSE:
            depth -= 1
        elif depth == 0 and (token in ("*", "&", "&&") or token.isspace()):
            if start is not None:
                tokens.append(text[start : match.start()])
                start = None
            if not token.isspace():
                tokens.append(token)
            continue
        if start is None:
            start = match.start()
    if start is not None:
        tokens.append(text[start:])
    return tokens


def type_spelling(text, named=None):
    """The parts of the type ``text``, or ``None`` for one with a declarator in parentheses.

    ``named(name)`` gives the name to use for a type name, or the type that it is an alias for.
    """
    words, qualifiers, pointers, reference = [], set(), [], ""
    text = str(text).strip()
    array = _EXTENTS.search(text)
    extents = tuple(re.findall(r"\[([^\[\]]*)\]", array[0]))
    for token in _tokens(text[: array.start()]):
        if token == "*":
            pointers.append(set())
        elif token in ("&", "&&"):
            reference = "&" if "&" in (token, reference) else token
        elif token in _QUALIFIERS:
            (pointers[-1] if pointers else qualifiers).add(token)
        elif pointers or reference or token[0] in "[(":
            return None
        else:
            words.append(token)
    name = re.sub(r"\s*::\s*", "::", " ".join(words))
    if not name:
        return None
    pointers = tuple(map(frozenset, pointers))
    if named is not None and (known := named(name)) != name:
        inner = type_spelling(known)
        if inner is None:
            return None
        if inner.extents and pointers:
            return None
        if inner.reference:
            # A reference has no qualifiers, and there is no pointer to one.
            return inner.referred(reference)
        inner = inner.with_outer(inner.outer | qualifiers)
        return replace(
            inner,
            pointers=(*inner.pointers, *pointers),
            reference=reference,
            extents=(*extents, *inner.extents),
        )
    return TypeSpelling(name, frozenset(qualifiers), pointers, reference, extents)
