"""Source types whose name is a CrossGL keyword, renamed before the source is parsed.

``struct sampler2D { ... };`` in CUDA, ``struct hull`` in Rust and ``struct match`` in Slang are ordinary types there.
CrossGL reads every one of its keywords and qualifiers as such wherever a type may stand, so an importer that kept the name
wrote CrossGL that does not parse, or gave the type its CrossGL meaning. The names differ per source language only in
what its own compiler reserves, so the rename is one step over the tokens of any of them: :func:`rename_keyword_types`
appends underscores to the name of each type the program declares under a CrossGL keyword until the program has no such
name yet (``hull_``), and to each use of it.

Members and variables may be spelled like the type (``float hull;``, ``p.hull``); they keep their name, which CrossGL
accepts there or the importer already changes. The WGSL importer renames every kind of name itself. Attributes (``#[spirv(fragment)]``, ``[[sample]]``) are not types.
"""

from __future__ import annotations

import copy
import functools

from .lexer import Lexer
from .parsing.vocabulary import (
    RESOURCE_MEMORY_QUALIFIER_NAMES,
    VARIABLE_QUALIFIER_NAMES,
)

__all__ = ["rename_keyword_types"]

# Words that qualify a declaration in CrossGL without being keywords of the lexer.
_QUALIFIERS = VARIABLE_QUALIFIER_NAMES | {"input", "output"}
_STAGE_WORDS = frozenset(
    {
        "amplification",
        "anyhit",
        "buffer",
        "callable",
        "closesthit",
        "compute",
        "intersection",
        "mesh",
        "miss",
        "object",
    }
)
_DECLARING = frozenset({"struct", "class", "enum", "union"})
_ALIASING = frozenset({"using", "type", "alias", "comptime"})
_VECTOR_TEMPLATES = (["vec2"], ["vec3"], ["vec4"])
_OPENING = {"{": "}", "(": ")", "[": "]"}
# Words before a type, where any other word means that the name after it is a variable or a member.
_BEFORE_TYPE = _DECLARING | _ALIASING | frozenset("""
        typedef typename return const constexpr volatile static inline extern in out inout new case else as impl for ref
        mut dyn sizeof alignof operator owned borrowed raises private protected public unsigned signed register restrict
        device constant thread threadgroup threadgroup_imageblock ray_data object_data uniform groupshared precise
        global local kernel private generic __global __local __constant __private __generic __kernel
        __device__ __host__ __global__ __shared__ __constant__ __managed__ __inline__ __forceinline__ __restrict__
        nointerpolation centroid linear noperspective sample point line triangle lineadj triangleadj row_major
        column_major unorm snorm globallycoherent indirect payload vertices indices primitives
        """.split())
# ``typedef unsigned int uint;`` in C and C++ declares what the CrossGL keyword means.
_SAME_TYPES = {
    "uchar": ("unsigned char",),
    "ushort": ("unsigned short", "unsigned short int"),
    "uint": ("unsigned", "unsigned int"),
}
_AFTER_NAME = frozenset({";", ",", "=", "[", ")", ":"})


def rename_keyword_types(tokens, *, source_names=None):
    """Rename types declared under CrossGL keywords, returning the same list when none need renaming.

    When supplied, source_names records the original spelling under each fresh name.
    """
    if not isinstance(tokens, list):
        return tokens
    texts = [_text(token) for token in tokens]
    declared = _declarations(tokens, texts)
    if not declared:
        return tokens
    used = set(texts)
    names = {}
    for text in sorted({texts[index] for index in declared}):
        candidate = f"{text}_"
        while candidate in used:
            candidate += "_"
        used.add(candidate)
        names[text] = candidate
    if source_names is not None:
        source_names.update((new, old) for old, new in names.items())
    renamed = list(tokens)
    for index in _uses(tokens, texts, names, declared):
        renamed[index] = _renamed(tokens[index], names[texts[index]])
    return renamed


@functools.lru_cache(maxsize=4096)
def _is_reserved(word):
    """Whether CrossGL reads ``word`` as anything but a name where a type may stand."""
    if word in _QUALIFIERS or word.lower() in RESOURCE_MEMORY_QUALIFIER_NAMES:
        return True
    return word.isidentifier() and Lexer(word).get_tokens()[0][0] != "IDENTIFIER"


def _text(token):
    return token[1] if isinstance(token, tuple) else token.value


def _names(token):
    """Whether ``token`` can be a name: an identifier, or a stage word that only the importer's lexer sets apart."""
    kind, text = token[:2] if isinstance(token, tuple) else (token.type, token.value)
    return kind == "IDENTIFIER" or text in _STAGE_WORDS


def _renamed(token, text):
    if isinstance(token, tuple):
        changed = tuple.__new__(type(token), ("IDENTIFIER", text, *token[2:]))
        if hasattr(token, "__dict__"):
            vars(changed).update(vars(token))
        return changed
    changed = copy.copy(token)
    changed.type = "IDENTIFIER"
    changed.value = text
    return changed


def _declarations(tokens, texts):
    """The positions of the names of types declared under a reserved word."""
    found = set()

    def add(index):
        if (
            index < len(tokens)
            and _names(tokens[index])
            and texts[index] not in _DECLARING  # enum class Mode
            and _is_reserved(texts[index])
        ):
            found.add(index)

    for index, text in enumerate(texts):
        if text in _DECLARING:
            # ``template <typename T> struct vec2`` is CrossGL's own ``vec2<T>``.
            template = index and texts[index - 1] == ">"
            if not (template and texts[index + 1 : index + 2] in _VECTOR_TEMPLATES):
                add(index + 1)
        elif text in _ALIASING and texts[index + 2 : index + 3] == ["="]:
            add(index + 1)
        elif text == "typedef":
            for name in _typedef_names(texts, index + 1):
                if " ".join(texts[index + 1 : name]) not in _SAME_TYPES.get(
                    texts[name], ()
                ):
                    add(name)
    return found


def _typedef_names(texts, index):
    """The positions of the names the ``typedef`` before ``index`` declares."""
    closing, last, names = [], None, []
    while index < len(texts):
        text = texts[index]
        if text in _OPENING:
            closing.append(_OPENING[text])
        elif closing and text == closing[-1]:
            closing.pop()
        elif not closing:
            if text in (",", ";"):
                if last is not None:
                    names.append(last)
                if text == ";":
                    break
            elif isinstance(text, str) and text.isidentifier():
                last = index
        index += 1
    return names


def _uses(tokens, texts, names, declared):
    attribute = 0
    for index, text in enumerate(texts):
        before = texts[index - 1] if index else None
        if text == "[" and (attribute or before in ("#", "[")):
            attribute += 1 if before != "[" or attribute else 2
        elif text == "[[":
            attribute += 2
        elif text == "]" and attribute:
            attribute -= 1
        elif text == "]]" and attribute:
            attribute -= 2
        if text not in names or not _names(tokens[index]):
            continue
        if index in declared:
            yield index
        elif attribute or before == ".":
            continue
        elif before == "->":
            # ``p->hull`` is a member, and ``fn f() -> hull {`` returns the type.
            if texts[index + 1 : index + 2] in (["{"], ["where"]):
                yield index
        elif not (
            _is_word(before)
            and before not in _BEFORE_TYPE
            and texts[index + 1 : index + 2]
            and texts[index + 1] in _AFTER_NAME
        ):
            yield index


def _is_word(text):
    return isinstance(text, str) and text.isidentifier()
