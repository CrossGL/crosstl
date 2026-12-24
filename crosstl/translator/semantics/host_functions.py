"""Functions that a source runs on the host, which no target writes.

The CUDA and HIP importers mark a function that launches a kernel with ``@host_function``
(:mod:`crosstl.backend.CUDA.host_functions`). A shader has no launch, so :func:`drop_host_functions` removes the
marked functions for every target but CrossGL.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["drop_host_functions"]

_CARRYING = frozenset({"cgl", "crossgl"})


def drop_host_functions(program, target) -> int:
    """Remove the functions of ``program`` marked ``@host_function``; returns how many."""
    if str(target or "").lower() in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    functions = program.functions or []
    kept = [item for item in functions if not _is_host_function(item)]
    if len(kept) != len(functions):
        program.functions = kept
    return len(functions) - len(kept)


def _is_host_function(function):
    return any(
        getattr(attribute, "name", None) == "host_function"
        for attribute in getattr(function, "attributes", None) or []
    )
