"""GLSL's per-vertex built-ins as named varyings, for Slang's and HLSL's tessellation and geometry stages.

HLSL has no ``gl_in[i].gl_ClipDistance[k]`` and no ``gl_PointSize``: a structure member with a system value semantic
carries each of them, as a varying's member carries its location. :func:`name_stage_builtins` declares a stage variable
with the built-in as its semantic, ``in float clipDistance[][2] @gl_ClipDistance;``, and lets the stage use that. The
passes that raise GLSL's stages into HLSL's form then treat it as any other varying.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .rewrite import set_child
from .stage_distances import distance_sizes
from .stage_varyings import FreshNames, int_literal, slots, stage_name, stages

__all__ = ["name_stage_builtins"]

_FLOAT = A.PrimitiveType("float")
_DISTANCES = frozenset({"gl_ClipDistance", "gl_CullDistance"})
_PER_VERTEX = frozenset({"gl_PointSize", *_DISTANCES})
_BLOCKS = {"gl_in": "in", "gl_out": "out"}
# The built-ins that each stage writes by their name.
_WRITTEN = {
    "geometry": _PER_VERTEX,
    "tessellation_control": frozenset(),
    "tessellation_evaluation": _PER_VERTEX | {"gl_Layer", "gl_ViewportIndex"},
}


class _Naming:
    def __init__(self, unnamed, sizes, fresh):
        self.unnamed = unnamed
        self.sizes, self.fresh = sizes, fresh
        self.named = {}

    def name(self, block, builtin):
        """The variable for ``builtin`` in ``block`` (``None`` for an output of its own), or ``None``."""
        key = block, builtin
        if builtin in self.unnamed:
            return None
        if key not in self.named:
            element = copy.deepcopy(_FLOAT)
            if builtin in _DISTANCES:
                if builtin not in self.sizes:
                    return None
                element = A.ArrayType(element, int_literal(self.sizes[builtin]))
            elif builtin not in _PER_VERTEX:
                element = A.PrimitiveType("int")
            if block is not None:
                element = A.ArrayType(element, None)
            direction = "out" if block is None else _BLOCKS[block]
            stem = f"{direction}{builtin[3:]}"
            self.named[key] = A.VariableNode(
                name=self.fresh(stem),
                var_type=element,
                attributes=[A.AttributeNode(builtin)],
                qualifiers=[direction],
            )
        return self.named[key].name

    def rewrite(self, body, written):
        for parent, field, key, node in list(slots(body)):
            if isinstance(node, A.MemberAccessNode):
                vertex = node.object_expr
                block = getattr(getattr(vertex, "array_expr", None), "name", None)
                if block not in _BLOCKS or node.member not in _PER_VERTEX:
                    continue
                name = self.name(block, node.member)
                if name is not None:
                    element = A.ArrayAccessNode(
                        A.IdentifierNode(name), vertex.index_expr
                    )
                    set_child(parent, field, key, element)
            elif isinstance(node, A.IdentifierNode) and node.name in written:
                name = self.name(None, node.name)
                if name is not None:
                    set_child(parent, field, key, A.IdentifierNode(name))


def _drop_declarations(program, stage):
    """Remove the declarations that give the built-ins a size, which the named variables have."""
    for holder, field in ((program, "global_variables"), (stage, "local_variables")):
        variables = getattr(holder, field, None)
        if variables:
            variables[:] = [v for v in variables if v.name not in _PER_VERTEX]
    for struct in program.structs or []:
        if struct.name == "gl_PerVertex":
            struct.members[:] = [m for m in struct.members if m.name not in _PER_VERTEX]


def name_stage_builtins(program, target, names) -> None:
    """Name the built-ins of the GLSL-form tessellation and geometry stages of ``program`` in ``names`` in place.

    Slang has the point size in vertex and geometry stages only, so its raising refuses the others.
    """
    sizes = fresh = None
    for stage in stages(program):
        written = _WRITTEN.get(stage_name(stage))
        entry = getattr(stage, "entry_point", None)
        if written is None or stage_name(stage) not in names:
            continue
        if entry is None or entry.parameters:
            continue
        if fresh is None:
            sizes, fresh = distance_sizes(program), FreshNames(program)
        sizeless = target == "slang" and stage_name(stage) != "geometry"
        naming = _Naming({"gl_PointSize"} if sizeless else (), sizes, fresh)
        functions = [entry, *(getattr(stage, "local_functions", None) or [])]
        if len(stages(program)) == 1:
            functions += program.functions or []
        for function in functions:
            naming.rewrite(function.body, written)
        if naming.named:
            stage.local_variables = [
                *(getattr(stage, "local_variables", None) or []),
                *naming.named.values(),
            ]
            _drop_declarations(program, stage)
