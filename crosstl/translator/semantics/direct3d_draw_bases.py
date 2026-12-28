"""Base-inclusive vertex and instance indices of programs that read the draw's bases, on Direct3D's system values.

``gl_VertexID`` (OpenGL 4.6 core profile, section 11.1.3.9), ``gl_VertexIndex``, ``gl_InstanceIndex`` and the MSL
inputs imported as them count from the draw's base vertex or instance; Direct3D's ``SV_VertexID`` and
``SV_InstanceID`` count from zero. HLSL reads the bases as ``SV_StartVertexLocation`` and ``SV_StartInstanceLocation``,
which need Shader Model 6.8.

A program that reads ``gl_BaseVertex`` or ``gl_BaseInstance`` needs that shader model already, and the usual reason to
read them is ``gl_VertexIndex - gl_BaseVertex``, which came out as ``SV_VertexID - SV_StartVertexLocation``: the base
was subtracted from an index that excludes it. :func:`add_direct3d_draw_bases` writes each base-inclusive index of such
a program as Direct3D's index plus the base, in place, before :mod:`.relative_vertex_ids` spells Direct3D's index.
The directx-12-draw-bases profile also does so for programs that do not read the bases explicitly.
Other programs keep the lower shader model, and their indices equal the source's for draws with zero bases.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_functions, iter_structs
from .relative_vertex_ids import RELATIVE_VERTEX_ID, _carries, _stages
from .rewrite import child_slots, get_child
from .spirv_instance_ids import _InstanceLowering

__all__ = [
    "DRAW_BASE_PROFILE",
    "DrawBaseUnsupportedError",
    "add_direct3d_draw_bases",
    "request_draw_bases",
]

DRAW_BASE_PROFILE = "directx-12-draw-bases"


def request_draw_bases(program, profile):
    """Keep the target choice until the inputs pass, before relative IDs become gl_VertexID."""
    if str(profile).strip().lower() == DRAW_BASE_PROFILE:
        program.annotations[DRAW_BASE_PROFILE] = True


_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang"})
_BASE_VERTEX = "gl_BaseVertex"
_BASE_INSTANCE = "gl_BaseInstance"


class DrawBaseUnsupportedError(TranslationDiagnostic):
    """A base-inclusive index in a position the rewrite cannot reach."""

    def __init__(self, builtin, detail, target):
        super().__init__(
            f"{builtin}, which includes the draw's base unlike Direct3D's system value: {detail}",
            target=target,
            code=f"{CODE_PREFIX}draw-base-unsupported",
        )


class _VertexIndex(_InstanceLowering):
    """Direct3D's index plus the base for a base-inclusive index."""

    builtin = "gl_VertexIndex"
    index = RELATIVE_VERTEX_ID
    base = _BASE_VERTEX
    base_stem = "cgl_base_vertex"
    operator = "+"

    def unsupported(self, detail):
        return DrawBaseUnsupportedError(self.builtin, detail, self.target)


class _VertexId(_VertexIndex):
    builtin = "gl_VertexID"


class _InstanceIndex(_VertexIndex):
    builtin = "gl_InstanceIndex"
    index = "gl_InstanceID"
    base = _BASE_INSTANCE
    base_stem = "cgl_base_instance"


def _reads_draw_base(program):
    """Whether ``program`` reads the base vertex or instance, which Direct3D offers from Shader Model 6.8 on."""
    declarations = [
        parameter
        for function in iter_functions(program)
        for parameter in function.parameters or []
    ]
    for struct in iter_structs(program):
        declarations.extend(getattr(struct, "members", None) or [])
    for stage in _stages(program):
        declarations.extend(getattr(stage, "local_variables", None) or [])
    if any(
        _carries(declaration, base)
        for declaration in declarations
        for base in (_BASE_VERTEX, _BASE_INSTANCE)
    ):
        return True
    stack = list(iter_functions(program))
    while stack:
        node = stack.pop()
        name = getattr(node, "builtin_name", None) or (
            node.name if isinstance(node, A.IdentifierNode) else None
        )
        if name in (_BASE_VERTEX, _BASE_INSTANCE):
            return True
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                stack.append(child)
    return False


def add_direct3d_draw_bases(program, target) -> None:
    """Write ``program``'s base-inclusive indices as Direct3D's plus the base when required, in place."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    if not program.annotations.get(DRAW_BASE_PROFILE) and not _reads_draw_base(program):
        return
    _VertexIndex(program, target).run()
    _VertexId(program, target).run()
    if str(target).lower() != "slang":
        # :mod:`.slang_vertex_indices` writes the instance index as this sum for every Slang program.
        _InstanceIndex(program, target).run()
