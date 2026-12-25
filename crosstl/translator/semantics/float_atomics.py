"""Atomics on floats that a target's own form has no place for.

``atomicAdd(sums[i], x)`` on a buffer of ``float`` comes from Metal's ``atomic_float``, CUDA's ``atomicAdd(float*,
float)`` and OpenCL's ``atomic_float``. Every generator writes the common forms itself. Where one refuses the memory
because of the pointer that leads to it, or has no compare-exchange on a float, the buffer is declared as ``uint``,
which binds the same memory, and :mod:`.memory_views` exchanges its words.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child
from .scoped_walk import ScopedWalker

__all__ = ["floats_need_words"]

_HLSL = frozenset({"hlsl", "directx"})
# The targets whose generators compare and exchange integers only.
_COMPARE_WORDS = frozenset({"vulkan", "spirv", "slang"})
_COMPARES = frozenset({"atomicCompSwap", "atomicCompareExchangeWeak"})


class _FloatAtomics(ScopedWalker):
    def __init__(self, program, defined, names):
        super().__init__(program)
        self.defined, self.found = defined, False
        self.names = names  # The functions that count, or ``None`` for all.

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            # The walker visits other nodes only, and an initializer cannot name what it declares.
            self.visit(node)
        super()._walk(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if self.found or not isinstance(child, A.FunctionCallNode):
                continue
            name = str(call_name(child) or "")
            if self.names is not None and name not in self.names:
                continue
            if name.startswith("atomic") and name not in self.defined:
                value = child.arguments and self.scope.infer(child.arguments[0])
                self.found = bool(value and value.kind == "f" and value.bits == 32)


def floats_need_words(program, target, source="", asked=False):
    """Whether ``program`` changes a ``float`` atomically that output for ``target`` keeps in a ``uint`` word.

    ``asked`` is whether the target's own form was refused. HLSL as ``source`` exchanges floats only: DXC rejects its
    other interlocked functions on them, and so do the generators.
    """
    names = None
    if str(source).lower() in _HLSL:
        names = frozenset({"atomicExchange"})
    if not asked:
        if target not in _COMPARE_WORDS:
            return False
        names = _COMPARES
    if not any(
        str(call_name(node) or "").startswith("atomic")
        for node in program.walk()
        if isinstance(node, A.FunctionCallNode)
    ):
        return False
    defined = {str(function.name) for function in iter_functions(program)}
    walker = _FloatAtomics(program, defined, names)
    walker.run_program()
    return walker.found
