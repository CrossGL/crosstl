"""Variables of CUDA, HIP and OpenCL C programs that are named like CUDA's thread built-ins.

``gridDim``, ``blockDim``, ``blockIdx``, ``threadIdx`` and ``warpSize`` are ordinary identifiers in OpenCL C, whose
reader shares HIP's grammar, and a parameter or a local variable of a CUDA function may hide them::

    __device__ int hash(int3 cell, uint3 gridDim) { return cell.y * gridDim.x + cell.x; }

:func:`rename_thread_builtin_variables` appends underscores to such a name, from its declaration to the end of its scope,
so that the parser reads only the built-ins themselves as such.
"""

from __future__ import annotations

from .keyword_type_names import _renamed, _text

__all__ = ["rename_thread_builtin_variables"]

_BUILTINS = frozenset({"threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize"})
_SOURCES = frozenset({"cuda", "hip", "opencl"})
_MEMBER = frozenset({".", "->", "::"})
_AFTER_NAME = frozenset({";", ",", "=", "[", ")", ":", "{", "("})
_NOT_A_TYPE = frozenset(
    "return else do case goto new delete throw typename sizeof and or not xor".split()
)
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_RECORDS = frozenset({"struct", "class", "union"})


def rename_thread_builtin_variables(tokens, source):
    """``tokens`` with every variable that is named like a thread built-in renamed; the same list when there is none."""
    if source not in _SOURCES or not isinstance(tokens, list):
        return tokens
    texts = [_text(token) for token in tokens]
    used = set(texts)
    if not used & _BUILTINS:
        return tokens
    found = {}
    if source == "opencl":
        found = {i: text for i, text in enumerate(texts) if text in _BUILTINS}
    else:
        for start, end in _scopes(texts):
            for index in range(start, end):
                if texts[index] == texts[start] and texts[index - 1] not in _MEMBER:
                    found[index] = texts[index]
    if not found:
        return tokens
    names = {}
    for text in sorted(set(found.values())):
        names[text] = f"{text}_"
        while names[text] in used:
            names[text] += "_"
    renamed = list(tokens)
    for index, text in found.items():
        renamed[index] = _renamed(tokens[index], names[text])
    return renamed


def _scopes(texts):
    """``(first token, end)`` of the scope of every variable named like a built-in: its name and what follows it."""
    open_brackets = []
    for index, text in enumerate(texts):
        if text in _CLOSING:
            open_brackets.append(index)
        elif text in (")", "]", "}") and open_brackets:
            open_brackets.pop()
        elif text in _BUILTINS and _is_declared(texts, index):
            if not open_brackets:
                continue
            bracket = open_brackets[-1]
            if texts[bracket] == "(":
                yield index, _end_of_function(texts, _end(texts, bracket))
            elif not _opens_record(texts, bracket):
                yield index, _end(texts, bracket)


def _is_declared(texts, index):
    """Whether the name at ``index`` follows its type: ``uint3 gridDim``, ``const int3& gridDim``."""
    if texts[index + 1 : index + 2] and texts[index + 1] not in _AFTER_NAME:
        return False
    before = index - 1
    reference = False
    while before > 0 and texts[before] in ("&", "*", "const", "__restrict__"):
        reference = reference or texts[before] in ("&", "*")
        before -= 1
    word = str(texts[before])
    if word == ">":
        return not reference
    if not word.isidentifier() or word in _NOT_A_TYPE | _BUILTINS:
        return False
    # ``f(a * gridDim)`` multiplies; ``int f(uint3* gridDim)`` declares, after the bracket or a comma.
    return not reference or str(texts[before - 1]) in ("(", ",", ";", "{", "}", "const")


def _end(texts, bracket):
    """The index of the bracket that closes the one at ``bracket``."""
    depth = 0
    for index in range(bracket, len(texts)):
        if texts[index] in _CLOSING:
            depth += 1
        elif texts[index] in (")", "]", "}"):
            depth -= 1
            if not depth:
                return index
    return len(texts)


def _end_of_function(texts, index):
    """The end of the body after the parameters that end at ``index``, or of the declaration without one."""
    while index < len(texts) and texts[index] != ";":
        if texts[index] == "{":
            return _end(texts, index)
        index += 1
    return index


def _opens_record(texts, bracket):
    for index in range(bracket - 1, -1, -1):
        if texts[index] in (";", "{", "}", ")"):
            return False
        if texts[index] in _RECORDS:
            return True
    return False
