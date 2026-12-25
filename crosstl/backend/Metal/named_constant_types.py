"""Types of the named constants a call argument mentions.

::

    constant constexpr uint32_t simdgroup_size = 32;

    template <typename I> void tile(constant Params<I>& p, uint32_t lane);
    tile(p, group * simdgroup_size + lane);

Deduction of ``I`` needs the type of every argument, and the locals and parameters of the caller do not include
``simdgroup_size``. ``NamedConstantTypes.type_of`` answers for a constant with a built-in scalar or vector type that is the
only declaration of its name in the source, so a local or parameter that hides it can not be given its type.
"""

from __future__ import annotations

import re
from typing import Any

from .builtin_type_spellings import canonical_builtin_type

__all__ = ["NamedConstantTypes"]

_CONSTANT_RE = re.compile(
    r"\b(?P<qualifiers>(?:(?:constant|constexpr|static|inline|const)\s+)+)"
    r"(?P<type>(?:unsigned|signed)(?:\s+(?:char|short|int|long))?|[A-Za-z_]\w*(?:\s*<\s*\w+\s*,\s*\d+\s*>)?)\s+(?P<name>[A-Za-z_]\w*)\s*[={]"
)
_NAME_RE = re.compile(r"(?:::)?(?:[A-Za-z_]\w*::)*(?P<name>[A-Za-z_]\w*)")
_NOT_A_TYPE = frozenset(
    {"return", "else", "case", "goto", "using", "namespace", "typename", "do"}
)

_LAST_WORD_RE = re.compile(r"\w+$")
_DECLARED_TYPE_END_RE = re.compile(
    r"<[^<>;{}()]*>$|\]\]$"
    r"|\b(?:constant|device|thread|threadgroup|const|auto|ray_data|object_data)\b[^;{}()]*[*&]$"
)


class NamedConstantTypes:
    """The declared types of the constants of ``code``, each looked up once."""

    def __init__(self, preprocessor: Any, code: str):
        self._preprocessor = preprocessor
        self._masked = preprocessor._mask_comments_and_literals(code)
        self._constants: dict[str, set[str]] = {}
        for match in _CONSTANT_RE.finditer(self._masked):
            if re.search(r"\b(?:constant|constexpr)\b", match.group("qualifiers")):
                self._constants.setdefault(match.group("name"), set()).add(
                    match.group("type")
                )
        self._types: dict[str, str | None] = {}

    def type_of(self, expression: str) -> str | None:
        """The type of ``expression`` when it is the name of such a constant."""

        match = _NAME_RE.fullmatch(re.sub(r"\s*::\s*", "::", expression.strip()))
        if match is None or match.group("name") not in self._constants:
            return None
        name = match.group("name")
        if name not in self._types:
            self._types[name] = self._declared_type(name)
        return self._types[name]

    def _declared_type(self, name: str) -> str | None:
        declared = self._constants[name]
        if len(declared) != 1 or self._declaration_count(name) != 1:
            return None
        preprocessor = self._preprocessor
        concrete = preprocessor._normalize_inferred_type(
            canonical_builtin_type(" ".join(next(iter(declared)).split()))
        )
        if concrete and preprocessor._is_metal_scalar_or_vector_type(concrete):
            return concrete
        return None

    def _declaration_count(self, name: str) -> int:
        """How many declarators of the source may introduce ``name``."""

        count = 0
        for match in re.finditer(
            rf"(?<![\w.:])(?<!->){re.escape(name)}\b\s*(?P<after>[=;,){{:\[(])(?!=)",
            self._masked,
        ):
            before = self._masked[max(0, match.start() - 200) : match.start()].rstrip()
            word = _LAST_WORD_RE.search(before)
            if word is not None:
                count += (
                    word.group() not in _NOT_A_TYPE and not word.group()[0].isdigit()
                )
            elif before.endswith(","):
                # `int a, name = 1;` declares it, `f(a, name)` does not.
                count += match.group("after") in {"=", ";"}
            else:
                # `vec<int, 2> name` and `device int* name`, not `a > name` or `a * name`.
                count += _DECLARED_TYPE_END_RE.search(before) is not None
        return count
