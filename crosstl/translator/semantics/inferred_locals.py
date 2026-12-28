"""Write the type of a ``let`` or ``auto`` local variable whose initializer has a known one.

``let a = vec3(1.0);`` declares no type, so every later pass and generator had to infer it, each with its own rules.
Where one could not, it read ``a`` as a scalar: ``all(isfinite(a))`` lost its ``all`` in WGSL and Metal, WGSL refused
``let d = a < b`` on vectors, and SPIR-V read ``let s = values[0]`` as a value of the buffer's type.

:func:`type_inferred_locals` writes the type once, before those passes, when the initializer is a scalar or vector of
32-bit numbers or booleans, an element or member whose declaration names its type, or a structure that a constructor
or a function returns. Any other variable is left to the generator.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    call_name,
    iter_functions,
    iter_structs,
)
from .scoped_walk import ScopedWalker

__all__ = ["InferredLocals", "type_inferred_locals"]

_SCALAR_NAMES = {INT32: "int", UINT32: "uint", FLOAT32: "float", BOOL: "bool"}
_UNKNOWN_TYPES = frozenset({"void", "auto"})


def type_inferred_locals(program, target) -> int:
    """Type the inferred locals of ``program`` in place; returns how many were typed. CrossGL output keeps ``let``."""
    if target in ("cgl", "crossgl") or not isinstance(program, A.ShaderNode):
        return 0
    walker = InferredLocals(program)
    walker.run_program()
    return walker.typed


def _is_untyped(type_node) -> bool:
    return type_node is None or (
        isinstance(type_node, (A.PrimitiveType, A.NamedType))
        and str(type_node.name).lower() in _UNKNOWN_TYPES
    )


def _has_large_literal(value):
    return any(
        isinstance(node, A.LiteralNode)
        and isinstance(node.value, int)
        and node.value > 0x7FFFFFFF
        for node in value.walk()
    )


class InferredLocals(ScopedWalker):
    typed = 0
    write_types = True

    def __init__(self, program):
        super().__init__(program)
        self.structures = {
            s.name
            for s in iter_structs(program)
            if not getattr(s, "generic_params", None)
        }
        self.returned = {}
        for function in iter_functions(program):
            self.returned.setdefault(function.name, []).append(
                None if function.generic_params else function.return_type
            )

    def _structure(self, value):
        """The structure that the constructor or call ``value`` returns, or ``None``."""
        if isinstance(value, A.ConstructorNode):
            name = getattr(value.constructor_type, "name", None)
        elif isinstance(value, A.FunctionCallNode) and not value.generic_args:
            name = call_name(value)
            if name not in self.structures and len(self.returned.get(name, ())) == 1:
                name = getattr(self.returned[name][0], "name", None)
        else:
            return None
        return A.NamedType(name, []) if name in self.structures else None

    def _walk(self, node):
        if (
            self.write_types
            and isinstance(node, A.VariableNode)
            and _is_untyped(node.var_type)
        ):
            inferred = self._initializer_type(node.initial_value)
            if inferred is not None:
                node.var_type = node.vtype = inferred
                self.typed += 1
        super()._walk(node)

    def declare(self, node):
        if not self.write_types and _is_untyped(node.var_type):
            # A check needs the local's type in scope without rewriting a CrossGL declaration.
            inferred = self._initializer_type(node.initial_value)
            if inferred is not None:
                self.scope.declare(node.name, inferred)
                return
        super().declare(node)

    def _initializer_type(self, value):
        if value is None:
            return None
        declared = self.scope.node_type(value)
        if isinstance(declared, (A.PrimitiveType, A.VectorType, A.MatrixType)):
            return None if _is_untyped(declared) else copy.deepcopy(declared)
        if isinstance(declared, A.NamedType) and declared.name in self.scope.structs:
            return copy.deepcopy(declared)
        structure = self._structure(value)
        if structure is not None:
            return structure
        inferred = self.scope.infer_certain(value)
        if inferred is not None and inferred.lanes == 1 and inferred.kind in "iu":
            # A literal above the range of ``int`` may still take the 32-bit type beside it (adaptive_literals.py).
            if inferred.bits == 64 and not _has_large_literal(value):
                return A.NamedType("int64" if inferred.kind == "i" else "uint64")
        name = _SCALAR_NAMES.get(inferred.scalar) if inferred is not None else None
        if name is None:
            return None
        scalar = A.PrimitiveType(name)
        return scalar if inferred.lanes == 1 else A.VectorType(scalar, inferred.lanes)
