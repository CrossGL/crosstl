"""The quads of a compute stage: the derivative group that it declares, or the one its thread group size forms.

``layout(derivative_group_quadsKHR) in;`` forms them from 2x2 blocks of the x and y local invocation ids, and
``layout(derivative_group_linearKHR) in;`` from four consecutive local invocation indices
(GL_KHR_compute_shader_derivatives). The HLSL importer writes the one that Shader Model 6.6 forms from the thread
group size.

HLSL and Slang have no declaration for them: DXC and slangc form the quads from the thread group size, and give
derivatives only to a thread group of even x and y or to one row of a multiple of four (DXC's "NumThreads to be 1D and
a multiple of 4, or 2D/3D with X and Y both being a multiple of 2"; slangc's errors E31210 and E31211).
:func:`check_formed_quads` refuses a stage that would read other quads there than those it declares, or no derivatives.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.call_graph import CallGraph
from ..codegen.stage_utils import compute_local_size
from ..host_workgroup_size import HostDefinedWorkgroupSizeError
from ..refusals import TargetRefusal
from .hub_types import call_name

__all__ = [
    "LINEAR",
    "QUADS",
    "QUAD_OPERATIONS",
    "check_formed_quads",
    "declared_derivative_group",
    "formed_derivative_group",
    "has_formed_derivatives",
    "sized_derivative_group",
    "thread_group_size",
]

QUADS = "quads"
LINEAR = "linear"
_LAYOUTS = {
    "derivative_group_quadskhr": QUADS,
    "derivative_group_quadsnv": QUADS,
    "derivative_group_linearkhr": LINEAR,
    "derivative_group_linearnv": LINEAR,
}


QUAD_OPERATIONS = frozenset(
    {
        "QuadAll",
        "QuadAny",
        "QuadReadAcrossDiagonal",
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadLaneAt",
    }
)
# Operations with derivatives, or with the implicit level that comes from them.
_DERIVATIVE_OPERATIONS = frozenset(
    {
        *(
            name + precision
            for name in ("dFdx", "dFdy", "fwidth")
            for precision in ("", "Coarse", "Fine")
        ),
        *(
            name + precision
            for name in ("ddx", "ddy", "fwidth")
            for precision in ("", "_coarse", "_fine")
        ),
        "texture",
        "textureCompare",
        "textureCompareOffset",
        "textureCompareProj",
        "textureCompareProjOffset",
        "textureOffset",
        "textureProj",
        "textureProjOffset",
        "textureQueryLod",
    }
)
_DESCRIPTIONS = {
    QUADS: "2x2 quads",
    LINEAR: "quads of four consecutive invocations",
    None: "no quads",
}
_THREAD_GROUP_STAGES = frozenset({"compute", "mesh", "task", "amplification", "object"})


def declared_derivative_group(stage):
    """:data:`QUADS`, :data:`LINEAR` or ``None``: the first derivative group that ``stage`` declares."""
    for qualifier in getattr(stage, "layout_qualifiers", None) or []:
        if getattr(qualifier, "direction", None) not in (None, "in"):
            continue
        for entry in getattr(qualifier, "entries", None) or []:
            group = _LAYOUTS.get(str(getattr(entry, "name", "")).lower())
            if group is not None:
                return group
    return None


def sized_derivative_group(size):
    """The quads that a thread group of ``size`` forms in HLSL, or ``None`` when it forms none."""
    x, y, z = size
    if x % 2 == 0 and y % 2 == 0:
        return QUADS
    return LINEAR if x * y * z % 4 == 0 else None


def thread_group_size(stage):
    """The thread group size that ``stage`` states as three integers, or ``None``."""
    try:
        size = compute_local_size(getattr(stage, "execution_config", None))
        return tuple(int(value) for value in size)
    except (HostDefinedWorkgroupSizeError, ValueError):
        return None


def formed_derivative_group(stage):
    """The quads that HLSL forms for ``stage``: ``None`` without any, and the declared ones for an unknown size."""
    kind = getattr(getattr(stage, "stage", None), "value", None)
    if str(kind) not in _THREAD_GROUP_STAGES:
        return None
    size = thread_group_size(stage)
    if size is None:
        return declared_derivative_group(stage)
    return sized_derivative_group(size)


def has_formed_derivatives(stage, target="directx"):
    """Whether HLSL, or Slang as ``target``, has derivatives in the thread group of ``stage``."""
    group = formed_derivative_group(stage)
    size = thread_group_size(stage)
    if group != LINEAR or size is None:
        return group is not None
    x, y, z = size
    return x % 4 == 0 and y == 1 and (z == 1 or target == "slang")


def _operation(node):
    if isinstance(node, A.WaveOpNode):
        return node.operation
    return call_name(node) if isinstance(node, A.FunctionCallNode) else None


def _reaches(program, stage, operations):
    """Whether the entry point of ``stage`` reaches one of ``operations``."""
    graph = CallGraph(program)
    pending = [
        index
        for index, function in enumerate(graph.functions)
        if function is stage.entry_point
    ]
    reached = set(pending)
    while pending:
        index = pending.pop()
        body = getattr(graph.functions[index], "body", None)
        if body is not None and any(
            _operation(node) in operations for node in body.walk()
        ):
            return True
        for callee in graph.edges[index]:
            if callee not in reached:
                reached.add(callee)
                pending.append(callee)
    return False


def check_formed_quads(program, target) -> None:
    """Refuse a stage whose thread group forms other quads on ``target`` than the stage declares."""
    target = str(target or "").lower()
    if target not in {"directx", "hlsl", "slang"}:
        return
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values():
        declared = declared_derivative_group(stage)
        if declared is None:
            continue
        formed = formed_derivative_group(stage)
        operations = _DERIVATIVE_OPERATIONS
        if formed != declared:
            operations = operations | QUAD_OPERATIONS
        elif has_formed_derivatives(stage, target):
            continue
        if _reaches(program, stage, operations):
            size = "x".join(map(str, thread_group_size(stage)))
            found = _DESCRIPTIONS[formed]
            if formed == declared:
                found = "no quads with derivatives"
            raise TargetRefusal(
                f"the stage declares {_DESCRIPTIONS[declared]} (layout(derivative_group_*)), and {target} takes them "
                f"from the thread group size: {size} forms {found}",
                target=target,
            )
