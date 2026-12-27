"""Local objects that hide a function template, such as ``Reducer<T, Op> reduce(shared);`` in candle's ``reduce``.

In the block of the object, ``reduce(value, i)`` calls its ``operator()`` ([basic.scope.hiding]). The passes that
instantiate templates look for calls by name, before every object has a concrete type, and take that for a call of the
template. The object gets a name of its own first.
"""

import re

from .name_patterns import any_name
from .text_scanners import mask_comments_and_literals

__all__ = ["rename_template_hiding_objects"]

_TEMPLATE_RE = re.compile(r"\btemplate\s*<")
_FUNCTION_NAME_RE = re.compile(r"(?<![\w.:>])([A-Za-z_]\w*)\s*\(")
_NOT_A_TYPE = frozenset(
    "return else case goto do delete throw new using typename operator co_return template struct class".split()
)
_WORD_BEFORE_RE = re.compile(r"(?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*$")
_BODY_QUALIFIERS_RE = re.compile(r"(?:\s*\b(?:const|noexcept|mutable)\b)+$")


def _matching_open(code, close):
    """The ``<`` that the ``>`` at ``close`` ends, or ``None``."""
    depth = 0
    for index in range(close, -1, -1):
        character = code[index]
        if character == ">":
            depth += 1
        elif character == "<":
            depth -= 1
            if not depth:
                return index
        elif character in ";{}":
            return None
    return None


def _statement_start(code, name_start):
    """Where the declaration that ends in the name at ``name_start`` begins, or ``None`` when none does."""
    position = name_start
    words = 0
    while True:
        text = code[:position].rstrip()
        if not text:
            return None
        if text[-1] == ">" and not words:
            opening = _matching_open(text, len(text) - 1)
            if opening is None:
                return None
            text = text[:opening].rstrip()
        # The window bounds the search: no declaration spells a longer name.
        word = _WORD_BEFORE_RE.search(text, max(0, len(text) - 200))
        if word is None:
            return len(text) if words and text[-1] in ";{}" else None
        if word.group(0) in _NOT_A_TYPE:
            return None
        words += 1
        position = word.start()


def _blocks(code):
    """``(start, end, is_statement_block)`` of each brace pair, outer ones first."""
    open_blocks, blocks = [], []
    for match in re.finditer(r"[{}]", code):
        position = match.start()
        if match.group() == "{":
            head = _BODY_QUALIFIERS_RE.sub(
                "", code[max(0, position - 200) : position].rstrip()
            ).rstrip()
            body = head.endswith(")")
            inner = bool(open_blocks) and open_blocks[-1][1]
            block = body or (
                inner
                and (
                    head[-1:] in ";{}" or re.search(r"\b(?:else|do)$", head) is not None
                )
            )
            open_blocks.append((position, block))
        elif open_blocks:
            start, block = open_blocks.pop()
            blocks.append((start, position, block))
    return sorted(blocks)


def _function_template_names(code):
    names = set()
    for match in _TEMPLATE_RE.finditer(code):
        depth, index = 0, match.end() - 1
        while index < len(code):
            depth += {"<": 1, ">": -1}.get(code[index], 0)
            index += 1
            if not depth:
                break
        stop = re.compile(r"[;{]").search(code, index)
        name = _FUNCTION_NAME_RE.search(
            code, index, stop.start() if stop else len(code)
        )
        if name is not None:
            names.add(name.group(1))
    return names


def rename_template_hiding_objects(code: str) -> str:
    """``code`` in which no local object that is called has the name of a function template."""
    if "template" not in code:
        return code
    masked = mask_comments_and_literals(code)
    names = _function_template_names(masked)
    if not names:
        return code
    blocks = None
    renamed = {}
    pattern = re.compile(rf"(?<![\w.:])({any_name(sorted(names))})\s*(?=[({{=;])")
    for match in pattern.finditer(masked):
        if match.start() in renamed or _statement_start(masked, match.start()) is None:
            continue
        if blocks is None:
            blocks = _blocks(masked)
        block = next(
            (item for item in reversed(blocks) if item[0] < match.start() < item[1]),
            None,
        )
        if block is None or not block[2]:
            continue
        name = match.group(1)
        rest = masked[match.end() : block[1]]
        if not re.search(rf"(?<![\w.:])(?<!->){name}\s*\(", rest):
            continue
        object_name = f"{name}_object"
        while re.search(rf"\b{object_name}\b", masked):
            object_name += "_"
        for use in re.finditer(
            rf"(?<![\w.:])(?<!->){name}\b(?!\s*::)", masked[match.start() : block[1]]
        ):
            renamed[match.start() + use.start()] = (name, object_name)
    if not renamed:
        return code
    pieces, position = [], 0
    for start in sorted(renamed):
        name, object_name = renamed[start]
        pieces += [code[position:start], object_name]
        position = start + len(name)
    return "".join([*pieces, code[position:]])
