"""glam's constructor functions called by their path, ``spirv_std::glam::vec3(..)``, as calls of the imported name.

The converter knows ``vec3(..)`` by its name alone, which ``use spirv_std::glam::vec3;`` makes valid Rust. The paths are
shortened in the token stream. A program with an item of the same name keeps the path.
"""

from __future__ import annotations

__all__ = ["shorten_glam_paths"]

_FUNCTIONS = frozenset(
    {
        *(
            f"{scalar}vec{count}"
            for scalar in ("", "d", "i", "u", "b", "i16", "u16", "i64", "u64")
            for count in (2, 3, 4)
        ),
        *(f"{scalar}mat{count}" for scalar in ("", "d") for count in (2, 3, 4)),
        *("vec3a", "mat3a", "quat", "dquat"),
    }
)


def shorten_glam_paths(tokens):
    """``tokens`` with ``glam::vec3(`` and ``spirv_std::glam::vec3(`` as ``vec3(``."""
    texts = [text for _kind, text in tokens]
    if "glam" not in texts:
        return tokens
    declared = {
        texts[index + 1] for index, text in enumerate(texts[:-1]) if text == "fn"
    }
    written = []
    for index, token in enumerate(tokens):
        written.append(token)
        if (
            token[1] in _FUNCTIONS
            and token[1] not in declared
            and texts[index + 1 : index + 2] == ["("]
            and texts[max(index - 2, 0) : index] == ["glam", "::"]
        ):
            outer = texts[max(index - 4, 0) : index - 2] == ["spirv_std", "::"]
            del written[-5 if outer else -3 : -1]
    return written
