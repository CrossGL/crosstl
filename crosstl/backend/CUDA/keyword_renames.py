"""Renames of source identifiers that CrossGL reads as keywords (#3386).

The CUDA, HIP and OpenCL C importers rename an identifier that CrossGL reserves, such as a
struct named ``let``, by appending an underscore. The new name must be one the source program
does not use: ``struct let`` next to ``struct let_`` would declare ``let_`` twice, and a local
``let`` inside the scope of a local ``let_`` would hide it.
"""

import re

from ...translator.semantics.hub_types import type_from_name
from ..common_ast import ASTNode
from .complex_functions import COMPLEX_TYPES
from .member_definitions import Tokens

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLAIN = frozenset({int, float, bool, type(None)})
_TYPEOF = frozenset({"__typeof__", "__typeof", "typeof"})


def source_identifier_names(ast_node):
    """Every identifier spelled in the strings of the parsed program ``ast_node``.

    That covers declared names, type spellings and member names. Words of a literal count too,
    which only makes a rename avoid a few more names.
    """
    texts, visited, pending = set(), set(), [ast_node]
    while pending:
        current = pending.pop()
        if type(current) is list:
            values = current
        elif isinstance(current, ASTNode):
            key = id(current)
            if key in visited:
                continue
            visited.add(key)
            values = current.__dict__.values()
        elif isinstance(current, dict):
            pending += current.keys()
            values = current.values()
        elif isinstance(current, (list, tuple, set, frozenset)):
            values = current
        elif isinstance(current, str):
            texts.add(str(current))
            continue
        elif hasattr(current, "__dict__") and id(current) not in visited:
            visited.add(id(current))
            values = vars(current).values()
        else:
            continue
        # Most fields are strings or other leaves. Read them without a stack round trip.
        for value in values:
            kind = type(value)
            if kind is str:
                texts.add(value)
            elif kind not in _PLAIN:
                pending.append(value)
    # A program repeats most of its texts, so each is read once.
    return frozenset(_IDENTIFIER.findall("\n".join(texts)))


def unused_identifier_name(name, used_names):
    """``name`` followed by the fewest underscores, at least one, that keep it out of ``used_names``."""
    candidate = f"{name}_"
    while candidate in used_names:
        candidate = f"{candidate}_"
    return candidate


# The vector and matrix types of CrossGL, whose names CUDA, HIP and OpenCL C leave to the program.
_CROSSGL_TYPE = re.compile(r"[iubd]?vec[234]|d?mat[234](?:x[234])?|ptr|array")
_RECORD_WORDS = frozenset({"struct", "class", "union"})
_AFTER_DECLARED_RECORD = frozenset({"{", ":", "final"})


def spell_complex_types(tokens, value, lexed):
    """``tokens`` with ``float2`` for ``cuFloatComplex``, which ``cuComplex.h`` declares as another name of it.

    ``lexed(text)`` gives the tokens of a text.
    """
    if not any(value(token) in COMPLEX_TYPES for token in tokens):
        return tokens
    vectors = {name: lexed(vector)[0] for name, vector in COMPLEX_TYPES.items()}
    return [
        vectors[value(token)] if value(token) in vectors else token for token in tokens
    ]


def rename_crossgl_types(tokens, value, renamed_token):
    """``tokens`` with another name for each structure of the program that is called like a type of CrossGL.

    A program that declares ``class vec3`` means this class by ``vec3``, not a vector of three floats. ``value(token)``
    is the text of a token and ``renamed_token(token, text)`` a copy of it with another text.
    """
    text = [item for item in map(value, tokens) if item.strip()]
    named = {name for name in map(str, text) if _CROSSGL_TYPE.fullmatch(name)}
    if not named:
        return tokens
    declared = {
        name
        for word, name, after in zip(text, text[1:], text[2:])
        if name in named and word in _RECORD_WORDS and after in _AFTER_DECLARED_RECORD
    } | {
        # ``typedef struct { ... } vec3;``
        name
        for brace, name, after in zip(text, text[1:], text[2:])
        if name in named and brace == "}" and after == ";"
    }
    if not declared:
        return tokens
    used = set(text)
    names = {name: unused_identifier_name(name, used) for name in declared}
    return [
        renamed_token(token, names[value(token)]) if value(token) in names else token
        for token in tokens
    ]


def name_array_parameters(tokens, value, lexed):
    """``tokens`` with a name for each parameter ``T (&)[N]`` that has none, so that the parsers read its size.

    ``template <typename T, int N> int count(T (&)[N]) { return N; }`` only asks for the size of its argument.
    ``value(token)`` is the text of a token and ``lexed(text)`` the tokens of a text.
    """
    at = [index for index, token in enumerate(tokens) if value(token).strip()]
    text = [value(tokens[index]) for index in at]
    found = [
        at[index + 1]
        for index, item in enumerate(text)
        if item in ("&", "&&") and text[index - 1 : index + 3] == ["(", item, ")", "["]
    ]
    if not found:
        return tokens
    used, named, start = set(text), [], 0
    for index in found:
        name = unused_identifier_name("array", used)
        used.add(name)
        named += [*tokens[start:index], *lexed(name)]
        start = index
    return [*named, *tokens[start:]]


_INTEGER_WORDS = frozenset({"signed", "unsigned", "char", "short", "int", "long"})


_SIGNS = ("signed", "unsigned")


def spell_typeof(tokens, value, renamed_token, lexed):
    """``tokens`` with GCC's ``__typeof__(x)``, which Clang has in CUDA, HIP and OpenCL C, as ``decltype(__typeof__(x))``.

    Unlike ``decltype(x)`` it is never a reference, which :mod:`.deduced_types` tells by the name.
    """
    if not any(value(token) in _TYPEOF for token in tokens):
        return tokens
    source = Tokens(tokens, value)
    before, behind = {}, {}
    for index, word in enumerate(source.text):
        if word not in _TYPEOF:
            continue
        closed = source.closing(index + 1)
        if closed is not None:
            before[source.at[index]] = lexed("decltype (")
            behind.setdefault(source.at[closed - 1], []).extend(lexed(")"))
    return [
        item
        for index, token in enumerate(tokens)
        for item in (
            *before.get(index, ()),
            renamed_token(token, "__typeof__") if value(token) in _TYPEOF else token,
            *behind.get(index, ()),
        )
    ]


def order_integer_words(tokens, value):
    """``tokens`` with the sign of each integer type in front and ``int`` behind, ``unsigned short int`` for
    ``int short unsigned``.

    C++ allows any order (C++17 [dcl.type.simple]p3), and the parsers read the usual one.
    """
    ordered, index = list(tokens), 0
    while index < len(ordered):
        run = [index] if value(ordered[index]) in _INTEGER_WORDS else []
        index += 1
        while run and index < len(ordered):
            text = value(ordered[index])
            if text.strip() and text not in _INTEGER_WORDS:
                break
            if text.strip():
                run.append(index)
            index += 1
        words = [ordered[at] for at in run]
        words.sort(
            key=lambda token: (value(token) not in _SIGNS) + (value(token) == "int")
        )
        for at, token in zip(run, words):
            ordered[at] = token
    return ordered


_MEMORY_SPACES = frozenset(
    {"__device__", "__constant__", "__shared__", "__managed__", "__host__"}
)


def order_memory_spaces(tokens, value):
    """``tokens`` with ``const`` behind the memory spaces it precedes, ``__device__ const T`` for ``const __device__ T``."""
    ordered, index = list(tokens), 0
    while index < len(ordered):
        start = index
        index += 1
        if value(ordered[start]) != "const":
            continue
        end = start
        for at in range(index, len(ordered)):
            text = value(ordered[at])
            if text in _MEMORY_SPACES:
                end = at
            elif text.strip() and text not in ("static", "inline"):
                break
        if end != start:
            ordered[start : end + 1] = [*ordered[start + 1 : end + 1], ordered[start]]
            index = end + 1
    return ordered


def spells_built_in_type(name, crossgl_type):
    """Whether ``typedef unsigned int uint;`` declares what the CrossGL type ``name`` is anyway."""
    named = type_from_name(name)
    return named is not None and named == type_from_name(crossgl_type)


def user_function_name(name, functions, used_names):
    """Keep a user function named f64 distinct from casts that the importer writes as f64(...)."""
    if isinstance(name, str):
        plain = name[2:] if name.startswith("::") else name
        if plain in functions and type_from_name(plain) is not None:
            return unused_identifier_name(plain, used_names)
    return name
