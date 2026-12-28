"""Structure templates that nothing names any more, left out of the program.

``template <typename T, int N> struct G { T v[N]; };`` becomes one structure for each list of types a Metal, CUDA or
Slang program names it with, and the template stays beside them. The Slang generator writes every structure of the
program, and wrote the template as a plain ``struct G { T v[N]; }`` whose ``T`` and ``N`` nothing declares, so slangc
rejected the file. The other generators leave templates out themselves.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _uninstantiated_templates
from .scoped_walk import program_stages

__all__ = ["drop_unused_templates"]

_TARGETS = frozenset({"slang"})


def drop_unused_templates(program, target) -> int:
    """Remove the generic structures no other code of ``program`` names for ``target``; returns how many."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    unused = _uninstantiated_templates(program, set())
    if not unused:
        return 0
    for owner in (program, *program_stages(program)):
        for field in ("structs", "local_structs"):
            structs = getattr(owner, field, None)
            if structs:
                structs[:] = [node for node in structs if id(node) not in unused]
    return len(unused)
