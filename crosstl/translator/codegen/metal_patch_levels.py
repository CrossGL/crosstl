"""Tessellation levels that a Metal post-tessellation function reads.

GLSL and HLSL hand the levels of a patch to its evaluation stage, ``gl_TessLevelOuter`` and ``SV_TessFactor``. Metal
hands them to its tessellator alone, which takes them from a buffer (Metal Shading Language Specification 4.1, section
2.18). A function that reads them gets that buffer as an argument, ``<entry>_tessellation_factors``, and the patch's
record in it: the host binds the buffer of ``setTessellationFactorBuffer`` there too. The record holds halves, so the
function sees the levels as the tessellator does.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.stage_varyings import int_literal
from .metal_tessellation_factors import FACTOR_COUNTS, FACTOR_STRUCTS, factor_structs

__all__ = ["LevelReads"]


class LevelReads:
    """The factor buffer of one post-tessellation function, whose patches are of ``patch_type``."""

    def __init__(self, ast, stage, patch_type, fresh, refuse):
        self.patch_type = patch_type
        self.factors = fresh(f"{stage.entry_point.name}_tessellation_factors")
        name = FACTOR_STRUCTS[patch_type]
        self.structs = factor_structs(ast, name, refuse)
        ast.structs = [*(ast.structs or []), *self.structs]
        stage.local_variables = [
            A.VariableNode(
                self.factors,
                A.PointerType(A.NamedType(name)),
                qualifiers=["readonly", "buffer"],
            ),
            *(stage.local_variables or []),
        ]

    def loads(self, patch, edge, inside):
        """Statements that load the levels of patch ``patch``.

        ``edge`` and ``inside`` give the variable for a level's index, or ``None`` where nothing holds that level.
        """
        edges, insides = FACTOR_COUNTS[self.patch_type]
        record = A.ArrayAccessNode(
            A.IdentifierNode(self.factors), A.IdentifierNode(patch)
        )
        levels = [("edgeTessellationFactor", index, edge) for index in range(edges)]
        levels += [
            ("insideTessellationFactor", index, inside) for index in range(insides or 1)
        ]
        statements = []
        for member, index, variable in levels:
            target = variable(index)
            if target is None:
                continue
            value = A.MemberAccessNode(record, member)
            if insides is not None or variable is edge:
                value = A.ArrayAccessNode(value, int_literal(index))
            value = A.FunctionCallNode(A.IdentifierNode("float"), [value])
            statements.append(
                A.ExpressionStatementNode(A.AssignmentNode(target, value))
            )
        return statements
