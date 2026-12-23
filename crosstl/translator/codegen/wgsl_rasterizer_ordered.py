"""Refuse rasterizer-ordered resources in WGSL output.

A rasterizer-ordered resource (CrossGL ``@rasterizer_ordered`` on a declaration
or a fragment entry parameter, HLSL's and Slang's ``RasterizerOrderedBuffer``
and ``RasterizerOrderedTexture2D``, MSL's ``[[raster_order_group(N)]]``) orders
the accesses that the fragments covering one pixel make to it by the order of
their primitives. WGSL has no rasterizer-ordered views and no fragment shader
interlock (the WebGPU shading language defines neither), so no WGSL program
keeps that order: the resource used to be declared as a plain storage texture
or buffer and the accesses of overlapping fragments ran in any order, with
nothing reporting that the ordering was lost. The program is refused instead,
naming every rasterizer-ordered resource it declares.
"""

from __future__ import annotations

from ..refusals import WGSLRefusal
from .stage_utils import collect_stage_entry_records, collect_stage_local_variables

__all__ = ["refuse_rasterizer_ordered_resources"]

_RASTERIZER_ORDERED = "rasterizer_ordered"


def _is_rasterizer_ordered(node) -> bool:
    return any(
        str(getattr(attribute, "name", attribute)).lower() == _RASTERIZER_ORDERED
        for attribute in getattr(node, "attributes", None) or ()
    )


def rasterizer_ordered_resources(ast) -> list[str]:
    """The names of the rasterizer-ordered resources ``ast`` declares, sorted."""
    declarations = list(getattr(ast, "global_variables", None) or ())
    declarations += collect_stage_local_variables(ast)
    # Metal import writes ``[[raster_order_group(N)]]`` on a fragment argument as an entry parameter marked
    # ``@rasterizer_ordered``; a helper parameter can carry the mark too.
    for _entry_id, _stage_name, func in collect_stage_entry_records(
        ast, None, {"fragment"}
    ):
        declarations += list(getattr(func, "parameters", None) or ())
    for func in getattr(ast, "functions", None) or ():
        declarations += list(getattr(func, "parameters", None) or ())
    return sorted(
        {
            str(node.name)
            for node in declarations
            if _is_rasterizer_ordered(node) and getattr(node, "name", None)
        }
    )


def refuse_rasterizer_ordered_resources(ast) -> None:
    """Raise :class:`WGSLRefusal` when ``ast`` declares a rasterizer-ordered resource."""
    resources = rasterizer_ordered_resources(ast)
    if resources:
        names = ", ".join(f"'{name}'" for name in resources)
        raise WGSLRefusal(
            f"WGSL has no rasterizer-ordered resources or fragment shader interlock, so it cannot order "
            f"the accesses overlapping fragments make to the rasterizer-ordered resource {names} "
            "(@rasterizer_ordered)"
        )
