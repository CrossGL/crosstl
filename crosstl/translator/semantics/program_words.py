"""The words a program holds, so that a pass for a construct the program never names does not walk it.

Most passes look for a few names: a type, a built-in function, an attribute. Each walks the whole program to find that
none is there, and most programs use few of these constructs. :func:`program_words` reads every name once, before the
first pass. A pass is skipped only when none of its names is among them, so the set may hold words that name something
else, but must not miss one. That is why only passes for constructs no other pass creates may be skipped this way.
"""

from __future__ import annotations

import re

from .. import ast as A

__all__ = [
    "ATOMIC_WORDS",
    "MATRIX_TYPE_WORDS",
    "ProgramWords",
    "STATIC_ASSERTIONS",
    "TEXTURE_WORDS",
    "WAVE_WORDS",
    "program_words",
]

# Parts of the names of every wave, quad and SIMD-group operation, attribute and mask, and of every node for one.
WAVE_WORDS = ("wave", "simd", "quad", "subgroup")
# Parts of the names of every texture, image and sampler type, of the operations on them, and of their nodes.
TEXTURE_WORDS = ("tex", "sampler", "image", "gather", "subpass")
# Parts of the names of every matrix type, ``float4x4``, ``mat3`` or ``matrix<T, 2, 2>``, and of the nodes for one.
MATRIX_TYPE_WORDS = ("matrix", "mat2", "mat3", "mat4", "2x", "3x", "4x")
# The node that every static assertion of a program is.
STATIC_ASSERTIONS = frozenset({"StaticAssertNode"})
# Parts of the names of every atomic type and operation, and of the buffer counters that become atomics.
ATOMIC_WORDS = (
    "atomic",
    "interlocked",
    "exchange",
    "fetch",
    "counter",
    "append",
    "consume",
)

_WORD = re.compile(r"\w+")
_SKIPPED_FIELDS = frozenset({"annotations", "parent", "source_location"})
_PLAIN_TYPES = (int, float, bool, type(None))


class ProgramWords:
    """The words of a program: the strings its nodes hold, the identifiers in them, and its nodes' class names."""

    def __init__(self, words):
        self.words = frozenset(words)
        self.text = "\n".join(self.words).lower()

    def any_of(self, names) -> bool:
        """Whether the program holds one of ``names``, exactly as spelled."""
        return not self.words.isdisjoint(names)

    def any_containing(self, *parts) -> bool:
        """Whether a word of the program contains one of ``parts``, which are lower case, in any case."""
        return any(part in self.text for part in parts)


def program_words(program) -> ProgramWords:
    """Read the words of ``program``: names, attributes, stage names and the text of literals."""
    words = set()
    seen = set()
    stack = [program]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            words.add(value)
            continue
        if isinstance(value, _PLAIN_TYPES) or id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, A.ASTNode):
            words.add(type(value).__name__)
            # The parser and importers keep a typedef as a variable with a
            # flag. Its name and underlying type alone do not identify it.
            if isinstance(value, A.VariableNode) and getattr(
                value, "is_type_alias", False
            ):
                words.add("typedef")
            stack.extend(
                held
                for field, held in vars(value).items()
                if held is not None and field not in _SKIPPED_FIELDS
            )
        elif isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)
        else:
            # An enumerator, such as a stage, or an object of another kind that holds a name.
            stack.extend(
                held
                for held in (
                    getattr(value, "value", None),
                    getattr(value, "name", None),
                )
                if isinstance(held, str)
            )
    for word in list(words):
        if not word.isidentifier():
            words.update(_WORD.findall(word))
    return ProgramWords(words)
