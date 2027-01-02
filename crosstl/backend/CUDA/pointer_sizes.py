"""``sizeof`` and ``alignof`` of pointer types and references in CUDA and HIP programs.

Only a type can end in ``*`` between the parentheses of ``sizeof``, and every pointer has 8 bytes. So the size of a
pointer is written as the one of ``double``, which the importers know in expressions, array extents and template
arguments. That is a keyword, so no declaration of the program changes it, and it doesn't matter that a name such as
the ``T`` of a template is not known as a type.
"""

from __future__ import annotations

__all__ = ["pointer_size_tokens"]

_QUERIES = ("sizeof", "alignof", "_Alignof", "__alignof", "__alignof__")
_QUALIFIERS = ("const", "volatile", "__restrict__", "__restrict", "restrict")
_OPEN = {"(": ")", "[": "]", "{": "}"}
_POINTER = "double"


def pointer_size_tokens(tokens, text, read):
    """``tokens`` where ``sizeof(T*)`` is ``sizeof(double)`` and ``sizeof(const T&)`` is ``sizeof(T)``.

    ``text(token)`` is the source text of a token, and ``read(source)`` gives the tokens of a text.
    """
    words = [str(text(token)) for token in tokens]
    result, done = [], 0
    for index, word in enumerate(words):
        if (
            word not in _QUERIES
            or index < done
            or words[index + 1 : index + 2] != ["("]
        ):
            continue
        start, end = index + 2, _closing(words, index + 1)
        if end is None:
            continue
        kept = _operand(words, start, end)
        if kept is None:
            continue
        pointer, first, last = kept
        result.extend(tokens[done:start])
        result.extend(read(_POINTER) if pointer else ())
        result.extend(tokens[first:last])
        done = end
    return [*result, *tokens[done:]] if done else tokens


def _operand(words, start, end):
    """Whether the type in ``words[start:end]`` is a pointer or an array of them, and which words to keep, or ``None``."""
    groups = end
    while words[groups - 1] == "]":
        opening = _opening(words, start, groups - 1)
        if opening is None:
            return None
        groups = opening
    last = groups
    while last > start and (
        words[last - 1] in _QUALIFIERS or words[last - 1].isspace()
    ):
        last -= 1
    if last - 1 > start:
        if words[last - 1] == "*":
            return True, groups, end
        if words[last - 1] in ("&", "&&") and groups == end:
            inner = _operand(words, start, last - 1)
            return inner or (False, start, last - 1)
    if _points_to_function_or_array(words, start, end):
        return True, end, end
    # A type has the size of its unqualified one.
    first = start
    while first < last and words[first] in _QUALIFIERS:
        first += 1
    if first == last or groups != end or (first, last) == (start, end):
        return None
    return False, first, last


def _points_to_function_or_array(words, start, end):
    """Whether ``words[start:end]`` is a type such as ``int (*)(float)`` or ``int (*)[4]``."""
    for index in range(start + 1, end - 3):
        if words[index : index + 3] == ["(", "*", ")"]:
            index += 3
            if words[index] == "(":
                return _closing(words, index) == end - 1
            while index < end and words[index] == "[":
                closing = _closing(words, index)
                if closing is None:
                    return False
                index = closing + 1
            return index == end
    return False


def _closing(words, start):
    """The index of the bracket that closes the one at ``start``, or ``None``."""
    closers = []
    for index in range(start, len(words)):
        word = words[index]
        if word in _OPEN:
            closers.append(_OPEN[word])
        elif closers and word == closers[-1]:
            closers.pop()
            if not closers:
                return index
        elif word in _OPEN.values():
            return None
    return None


def _opening(words, start, end):
    """The index of the ``[`` that the ``]`` at ``end`` closes, not before ``start``, or ``None``."""
    depth = 0
    for index in range(end, start - 1, -1):
        depth += (words[index] == "]") - (words[index] == "[")
        if not depth:
            return index
    return None
