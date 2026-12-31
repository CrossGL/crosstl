"""What Metal's two atomic operations on 64-bit texels cannot do.

Metal 3.1 changes a texel of a ``texture2d<ulong, access::read_write>`` with ``atomic_min`` or ``atomic_max``, which
return nothing. HLSL's ``InterlockedMax(image[p], value)`` and GLSL's ``imageAtomicMax`` as a statement are such calls.
A result that the program reads, the other operations, and signed texels have no counterpart: a texel cannot be locked
while a shader computes the new value from the old one, and the minimum of the bits is not the minimum of signed
numbers.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..refusals import TargetRefusal
from ..wide_image_types import WIDE_IMAGE_TYPES
from .hub_types import call_name, resource_declarations
from .image_atomic_formats import named_resource_type
from .rewrite import iter_subtree_nodes
from .scoped_walk import ScopedWalker, parameter_type

__all__ = [
    "WideImageUnsupportedError",
    "refuse_wide_image_operations",
]

_WIDE = re.compile("|".join(sorted(WIDE_IMAGE_TYPES, key=len, reverse=True)))
_TEXTURES = frozenset(
    f"u64image{shape}" for shape in ("1D", "1DArray", "2D", "2DArray", "3D")
)
_ORDERED = frozenset({"imageAtomicMin", "imageAtomicMax"})


class WideImageUnsupportedError(TargetRefusal):
    """An operation on an image of 64-bit integers that the target lacks."""


def refuse_wide_image_operations(program, target) -> None:
    """Raise :class:`WideImageUnsupportedError` for images and operations on 64-bit texels that Metal lacks."""
    if target != "metal" or not isinstance(program, A.ShaderNode):
        return
    wide = False
    for declaration in resource_declarations(program):
        named = named_resource_type(parameter_type(declaration), _WIDE)
        if named is None:
            continue
        wide = True
        if named.name not in _TEXTURES:
            raise WideImageUnsupportedError(
                f"Metal has no counterpart of the {named.name} '{declaration.name}': its textures of 64-bit integers "
                "are unsigned, and have one to three dimensions"
            )
    if wide:
        _Operations(program).run_program()


class _Operations(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.statements = {
            id(node.expression)
            for node in iter_subtree_nodes(program)
            if isinstance(node, A.ExpressionStatementNode)
        }

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name = str(call_name(node))
        if not name.startswith("imageAtomic"):
            return
        image = named_resource_type(self.scope.node_type(node.arguments[0]), _WIDE)
        if image is None:
            return
        if name not in _ORDERED:
            raise WideImageUnsupportedError(
                f"Metal has no '{name}' for 64-bit texels, only imageAtomicMin and imageAtomicMax"
            )
        if id(node) not in self.statements:
            raise WideImageUnsupportedError(
                f"Metal's 64-bit texture atomics return nothing, and the result of '{name}' is used"
            )
