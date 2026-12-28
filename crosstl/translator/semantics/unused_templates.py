"""Leave out templates that no part of the shader names.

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


def _drop_unused_metal_functions(program):
    # The importer specializes a called Metal template. Rust type-checks
    # even a template without a caller, e.g. T + 1 with unconstrained T.
    # Keep library exports when there is no shader entry point.
    functions = getattr(program, "functions", None)
    if not functions or not program.stages:
        return 0
    templates = {fn.name for fn in functions if getattr(fn, "generic_params", None)}
    if not templates:
        return 0
    for node in program.walk():
        if isinstance(node, A.IdentifierNode):
            templates.discard(node.name)
        elif isinstance(node, A.FunctionCallNode) and isinstance(node.function, str):
            templates.discard(node.function)
        if not templates:
            return 0
    size = len(functions)
    functions[:] = [
        fn
        for fn in functions
        if not getattr(fn, "generic_params", None) or fn.name not in templates
    ]
    return size - len(functions)


def drop_unused_templates(program, target, *, source="") -> int:
    """Remove the templates no other code of ``program`` names for ``target``; returns how many."""
    if target == "rust" and source == "metal" and isinstance(program, A.ShaderNode):
        return _drop_unused_metal_functions(program)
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
