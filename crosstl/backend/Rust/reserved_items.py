"""New names for the Rust constants, statics and functions whose names CrossGL reserves.

``const half: f32`` and ``fn output()`` are ordinary Rust items, but CrossGL reads these names as keywords. Parameters and
locals get other names where they are declared, and types in :mod:`crosstl.translator.keyword_type_names`. These items are
named all over the program, in paths and patterns too, so :func:`rename_reserved_items` renames them in the token stream,
before the program is parsed. Names inside attributes (``#[spirv(output)]``) belong to rust-gpu and stay.
"""

from ..CUDA.keyword_renames import unused_identifier_name
from .import_tables import CROSSGL_RESERVED_IDENTIFIERS

_ITEMS = frozenset({"CONST", "STATIC", "FN"})


class ItemName(str):
    """The new name of an item, which keeps the one it has in the ``source``."""

    source: str


def rename_reserved_items(tokens):
    """``tokens`` with every reserved item name replaced by one the program does not use."""
    methods = _method_positions(tokens)
    reserved = set()
    for index, (item, _text) in enumerate(tokens):
        if item not in _ITEMS or index in methods:
            continue
        # ``static mut half: f32``
        mutable = item == "STATIC" and tokens[index + 1 : index + 2] == [("MUT", "mut")]
        for kind, name in tokens[index + 1 + mutable : index + 2 + mutable]:
            if kind == "IDENTIFIER" and name in CROSSGL_RESERVED_IDENTIFIERS:
                reserved.add(name)
    if not reserved:
        return tokens
    used = {text for kind, text in tokens if kind == "IDENTIFIER"}
    names = {name: ItemName(unused_identifier_name(name, used)) for name in reserved}
    for name, changed in names.items():
        changed.source = name
    renamed, depth = [], 0
    for index, (kind, text) in enumerate(tokens):
        if kind == "LBRACKET" and (depth or _opens_attribute(tokens, index)):
            depth += 1
        elif kind == "RBRACKET" and depth:
            depth -= 1
        elif kind == "IDENTIFIER" and not depth and text in names:
            text = names[text]
        renamed.append((kind, text))
    return renamed


def _opens_attribute(tokens, index):
    before = [kind for kind, _text in tokens[max(index - 2, 0) : index]]
    return before[-1:] == ["POUND"] or (
        len(before) == 2 and before[0] == "POUND" and tokens[index - 1][1] == "!"
    )


def _method_positions(tokens):
    """The positions inside ``impl`` and ``trait`` blocks, whose functions CrossGL names after the type."""
    positions, depth, opened = set(), 0, None
    expected = False
    for index, (kind, _text) in enumerate(tokens):
        if kind in ("IMPL", "TRAIT") and depth == 0:
            expected = True
        elif kind == "SEMICOLON" and depth == 0:
            expected = False
        elif kind == "LBRACE":
            if expected and opened is None:
                opened, expected = depth, False
            depth += 1
        elif kind == "RBRACE":
            depth -= 1
            if opened == depth:
                opened = None
        if opened is not None:
            positions.add(index)
    return positions
