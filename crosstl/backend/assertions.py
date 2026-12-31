"""The ``assert`` macro of ``<assert.h>`` in CUDA and HIP sources, and of ``<metal_stdlib>`` ([cassert.syn], C11 7.2).

The header defines ``assert(e)`` as ``((void)0)`` where ``NDEBUG`` is defined when it is included, and as a check that
stops the kernel otherwise. The importers read no system header, so :func:`include_assertions` does its part here.
"""

from __future__ import annotations

from .DirectX.preprocessor import Macro

__all__ = ["disable_assertions", "include_assertions"]

_HEADERS = frozenset({"<assert.h>", "<cassert>", '"assert.h"', '"cassert"'})
_METAL_HEADERS = frozenset({"<metal_assert>", "<metal_stdlib>"})
_DISABLED = "((void)0)"


def disable_assertions(macros) -> None:
    """Define ``assert`` as nothing, unless the program gave it another meaning, where ``NDEBUG`` is defined."""
    if "NDEBUG" in macros:
        macros.setdefault(
            "assert", Macro(name="assert", params=["expression"], replacement=_DISABLED)
        )


def include_assertions(macros, header) -> None:
    """Define or remove ``assert`` as ``#include header`` does; each inclusion looks at ``NDEBUG`` again."""
    if header.strip() in _HEADERS:
        macros.pop("assert", None)
        disable_assertions(macros)
    elif header.strip() in _METAL_HEADERS:
        disable_assertions(macros)
