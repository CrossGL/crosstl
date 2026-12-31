"""Typedefs of numbers and vectors in sources with templates: ``typedef ushort T;`` and ``using Vec = float2;``.

Such a name is the type itself ([dcl.typedef]/1), so ``scale(r * 2)`` of ``typedef float real; real r;`` calls
``scale<float>``, and ``add(a + b)`` of two ``T`` calls ``add<int>``. The passes that deduce template arguments work on
the source text and know arithmetic only for the names of Metal's own types. :func:`expand_number_typedefs` writes
those names, in the block or the file that declares the typedef.

A name that also stands for something else there, a variable, a member, a template parameter or an enumerator, or that is
used in front of the typedef, is left alone, and so are the typedefs of structures and namespaces, which other code reaches with a qualified name.
``bfloat16_t`` and the other names that Metal and MLX share are types of their own to the importer.
"""

from __future__ import annotations

import re

from .builtin_type_spellings import one_word_integer_types
from .text_scanners import mask_comments_and_literals

__all__ = ["expand_number_typedefs"]

_TYPE = r"(?:(?:::\s*)?metal\s*::\s*)?(?:unsigned\s+|signed\s+)?[a-z]\w*"
_TYPEDEF = re.compile(
    rf"(?<![\w.])(?:typedef\s+(?P<first>{_TYPE})\s+(?P<name>[A-Za-z_]\w*)"
    rf"|using\s+(?P<alias>[A-Za-z_]\w*)\s*=\s*(?P<second>{_TYPE}))\s*;"
)
_BRACE = re.compile(r"[{}]")
# The head of a block whose names other code can reach with a qualified name.
_NAMED_BLOCK = re.compile(r"\b(?:struct|class|union|namespace|enum)\b[^()]*$")
_BEFORE_TYPE = frozenset(
    "const constant constexpr device thread threadgroup volatile static inline mutable extern return case else do "
    "operator sizeof alignof decltype typedef".split()
)
_WORD_BEFORE = re.compile(r"([A-Za-z_]\w*)\s*$")


def _enclosing_block(code, position):
    """The ``(start, end)`` of the block around ``position``, or ``None`` when other code can name what it declares."""
    opened = []
    for match in _BRACE.finditer(code, 0, position):
        if match.group() == "{":
            opened.append(match.start())
        elif opened:
            opened.pop()
    if not opened:
        return 0, len(code)
    start = opened[-1]
    if _NAMED_BLOCK.search(re.split(r"[;{}]", code[:start])[-1]):
        return None
    depth = 0
    for match in _BRACE.finditer(code, start):
        depth += 1 if match.group() == "{" else -1
        if depth == 0:
            return start, match.start()
    return None


def _uses(code, name, start, end, declaration):
    """The spans of ``name`` in ``code[start:end]``, or ``None`` if it is not a type at one of them."""
    word = rf"\b{name}\b"
    text = code[start:end]
    if re.search(rf"\benum\b[^;{{}}]*\{{[^{{}}]*{word}", text) or re.search(
        rf"\[\[[^\]]*{word}", text
    ):
        return None
    spans = []
    for match in re.finditer(word, text):
        begin, stop = start + match.start(), start + match.end()
        if declaration[0] <= begin < declaration[1]:
            continue
        if begin < declaration[0]:
            # In front of the declaration the name is another one, or none.
            return None
        before, after = code[:begin].rstrip()[-2:], code[stop:].lstrip()[:2]
        previous = _WORD_BEFORE.search(code[max(0, begin - 80) : begin])
        if (
            before.endswith((".", "->", "::"))
            or after == "::"
            or (previous is not None and previous[1] not in _BEFORE_TYPE)
            or (before[-1:] in ("*", "&", ">") and after[:1] in tuple(";,)=[:"))
        ):
            return None
        spans.append((begin, stop))
    return spans


def expand_number_typedefs(preprocessor, code: str) -> str:
    """Write the number or vector type for each typedef of one in ``code``, when it has templates."""
    known = preprocessor._METAL_SCALAR_VECTOR_TYPES
    if "template" not in code:
        return code
    kept = set()
    while True:
        masked = mask_comments_and_literals(code)
        for match in _TYPEDEF.finditer(masked):
            name = match["name"] or match["alias"]
            written = re.sub(r".*::\s*", "", match["first"] or match["second"])
            spelled = one_word_integer_types(" ".join(written.split()))
            if (name, match.start()) in kept or name in known or spelled not in known:
                continue
            if masked[: match.start()].rstrip().endswith(">"):
                # ``template <typename T> using Real = float;``
                continue
            block = _enclosing_block(masked, match.start())
            spans = block and _uses(masked, name, *block, match.span())
            if spans is None:
                kept.add((name, match.start()))
                continue
            replaced = [(match.start(), match.end(), "")]
            replaced += [(*span, spelled) for span in spans]
            code = preprocessor._apply_text_replacements(code, sorted(replaced))
            break
        else:
            return code
