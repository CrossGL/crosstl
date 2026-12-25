"""Float atomics for the targets that have atomic operations on integers only.

``atomicAdd(sums[i], x)`` on a buffer of ``float`` comes from Metal's ``atomic_float``, CUDA's ``atomicAdd(float*,
float)`` and OpenCL's ``atomic_float``. WGSL has ``atomic<i32>`` and ``atomic<u32>`` only (WGSL section 6.2.8), Slang's
interlocked functions take integers, and SPIR-V needs ``VK_EXT_shader_atomic_float`` for it. A buffer that a float
atomic changes is therefore declared as ``uint``, which binds the same memory, and :mod:`.memory_views` exchanges its
words. GLSL and HLSL output have a form of their own and need this one only where theirs has no place for the memory.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child
from .scoped_walk import ScopedWalker

__all__ = ["floats_need_words"]

_HLSL = frozenset({"hlsl", "directx"})
_INTEGERS_ONLY = frozenset({"vulkan", "spirv", "wgsl", "slang"})


class _FloatAtomics(ScopedWalker):
    def __init__(self, program, defined, exchanges_only):
        super().__init__(program)
        self.defined, self.found = defined, False
        self.exchanges_only = exchanges_only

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
            if self.exchanges_only and name != "atomicExchange":
                continue
            if name.startswith("atomic") and name not in self.defined:
                value = child.arguments and self.scope.infer(child.arguments[0])
                self.found = bool(value and value.kind == "f" and value.bits == 32)


def floats_need_words(program, target, source="", asked=False):
    """Whether ``program`` changes a ``float`` atomically that output for ``target`` keeps in a ``uint`` word.

    ``asked`` is whether the target's own form was refused. HLSL as ``source`` exchanges floats only: DXC rejects its
    other interlocked functions on them, and so do the generators.
    """
    if target not in _INTEGERS_ONLY and not asked:
        return False
    if not any(
        str(call_name(node) or "").startswith("atomic")
        for node in program.walk()
        if isinstance(node, A.FunctionCallNode)
    ):
        return False
    defined = {str(function.name) for function in iter_functions(program)}
    walker = _FloatAtomics(program, defined, str(source).lower() in _HLSL)
    walker.run_program()
    return walker.found
