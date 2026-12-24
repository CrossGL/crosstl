"""Write the type of a ``let`` or ``auto`` local variable whose initializer has a known one.

``let a = vec3(1.0);`` declares no type, so every later pass and generator had to infer it, each with its own rules.
Where one could not, it read ``a`` as a scalar: ``all(isfinite(a))`` lost its ``all`` in WGSL and Metal, WGSL refused
``let d = a < b`` on vectors, and SPIR-V read ``let s = values[0]`` as a value of the buffer's type.

:func:`type_inferred_locals` writes the type once, before those passes, when the initializer is a scalar or vector of
32-bit numbers or booleans, or an element or member whose declaration names its type. Any other variable is left to
the generator.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import BOOL, FLOAT32, INT32, UINT32
from .scoped_walk import ScopedWalker

__all__ = ["type_inferred_locals"]

_SCALAR_NAMES = {INT32: "int", UINT32: "uint", FLOAT32: "float", BOOL: "bool"}
_UNKNOWN_TYPES = frozenset({"void", "auto"})


def type_inferred_locals(program, target) -> int:
    """Type the inferred locals of ``program`` in place; returns how many were typed. CrossGL output keeps ``let``."""
    if target in ("cgl", "crossgl") or not isinstance(program, A.ShaderNode):
        return 0
    walker = _InferredLocals(program)
    walker.run_program()
    return walker.typed


def _is_untyped(type_node) -> bool:
    return type_node is None or (
        isinstance(type_node, (A.PrimitiveType, A.NamedType))
        and str(type_node.name).lower() in _UNKNOWN_TYPES
    )


class _InferredLocals(ScopedWalker):
    typed = 0

    def _walk(self, node):
        if isinstance(node, A.VariableNode) and _is_untyped(node.var_type):
            inferred = self._initializer_type(node.initial_value)
            if inferred is not None:
                node.var_type = node.vtype = inferred
                self.typed += 1
        super()._walk(node)

    def _initializer_type(self, value):
        if value is None:
            return None
        declared = self.scope.node_type(value)
        if isinstance(declared, (A.PrimitiveType, A.VectorType, A.MatrixType)):
            return None if _is_untyped(declared) else copy.deepcopy(declared)
        if isinstance(declared, A.NamedType) and declared.name in self.scope.structs:
            return copy.deepcopy(declared)
        inferred = self.scope.infer_certain(value)
        name = _SCALAR_NAMES.get(inferred.scalar) if inferred is not None else None
        if name is None:
            return None
        scalar = A.PrimitiveType(name)
        return scalar if inferred.lanes == 1 else A.VectorType(scalar, inferred.lanes)
