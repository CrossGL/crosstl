"""HLSL's functions that correct tessellation factors, for the targets without them.

``ProcessQuadTessFactorsAvg`` and its eight relatives take the raw edge factors of a patch and a scale for the inside.
They return the edge factors that the tessellator will use, and inside factors derived from the average, the least or
the greatest edge. Direct3D alone has them. :func:`write_tessellation_factor_functions` adds a definition of each one
that the program calls, following ``TranslateProcessTessFactors`` of DXC (``lib/HLSL/HLOperationLower.cpp``):

* a factor is clamped to the range of the hull shader's ``partitioning``, and rounded up to an integer or a power of two
  for the partitionings of those names;
* with ``fractional_odd`` an inside factor below 3 would snap to 1 while the edges are finer, so it is replaced by the
  unscaled factor of the edges, up to 3, and the two axes of ``Process2DQuad*`` stay equal below 3.

DXC converts factors to integers where it means their bits, so that its ``pow2`` factors are wrong, and it gives the
density of isolines the value of their detail. The definitions here round up to a power of two, and use the density.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..refusals import TargetRefusal
from ..stage_utils import normalize_stage_name
from .builtin_definitions import parsed_function
from .hub_types import call_name, iter_functions
from .rewrite import clone, iter_subtree_nodes, set_child
from .scoped_walk import program_stages

__all__ = ["write_tessellation_factor_functions"]

_NATIVE = frozenset({"directx", "slang"})
_FUNCTION = re.compile(
    r"Process(?P<shape>Tri|Quad|2DQuad)TessFactors(?P<reduction>Avg|Max|Min)"
)
_ISOLINE = "ProcessIsolineTessFactors"
_PREFIX = "cgl_rule_"
# Calls of functions with this prefix count as writing their arguments (hub_types.py).
_OUT_PREFIX = "cgl_rule_builtin_out_"
_RANGES = {
    "integer": ("1.0", "64.0"),
    "pow2": ("1.0", "64.0"),
    "fractional_odd": ("1.0", "63.0"),
    "fractional_even": ("2.0", "64.0"),
}
_POWER_OF_TWO = """uint bits = floatBitsToUint(factor);
    uint exponent = bits & 2139095040u;
    if ((bits & 8388607u) != 0u) {
        exponent = exponent + 8388608u;
    }
    return uintBitsToFloat(exponent);"""


def write_tessellation_factor_functions(program, target) -> None:
    """Define the tessellation factor functions that ``program`` calls, for a ``target`` that has none."""
    if target in _NATIVE or not isinstance(program, A.ShaderNode):
        return
    declared = {function.name for function in iter_functions(program)}
    # Hull stages can share a helper or a body. Rewrite each call once.
    calls = {
        id(node): node
        for function in iter_functions(program)
        for node in iter_subtree_nodes(function.body)
        if isinstance(node, A.FunctionCallNode)
        and _is_factor_function(call_name(node))
        and call_name(node) not in declared
    }
    if not calls:
        return
    partitioning = _partitioning(program, target)
    if partitioning is None:
        return
    texts = _shared_texts(partitioning)
    for node in calls.values():
        name = call_name(node)
        helper = _OUT_PREFIX + name
        if helper not in texts:
            texts[helper] = _definition(name, partitioning)
        set_child(node, "function", None, A.IdentifierNode(helper))
    program.functions = [
        *(clone(parsed_function(text)) for text in texts.values()),
        *(program.functions or []),
    ]


def _is_factor_function(name):
    return isinstance(name, str) and (
        name == _ISOLINE or _FUNCTION.fullmatch(name) is not None
    )


def _partitioning(program, target):
    """The partitioning that the hull stage of ``program`` states, or ``None`` without a hull stage."""
    found = set()
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if normalize_stage_name(stage.stage) != "tessellation_control" or not entry:
            continue
        for attribute in getattr(entry, "attributes", None) or []:
            if attribute.name == "partitioning" and attribute.arguments:
                argument = attribute.arguments[0]
                name = getattr(argument, "value", None) or argument.name
                found.add(str(name).strip('"'))
    if not found:
        return None
    if len(found) > 1 or not found <= set(_RANGES):
        raise TargetRefusal(
            f"{target} output cannot correct tessellation factors for the partitionings {sorted(found)}: the "
            "Process*TessFactors* functions follow the one partitioning of the hull shader"
        )
    return found.pop()


def _shared_texts(partitioning):
    lowest, highest = _RANGES[partitioning]
    rounded = {"integer": "return ceil(factor);", "pow2": _POWER_OF_TWO}
    # A comparison with NaN is false, and HLSL's max(NaN, x) is x.
    return {
        f"{_PREFIX}tess_clamp": (
            f"""float {_PREFIX}tess_clamp(float factor) {{
    return factor > {lowest} ? min(factor, {highest}) : {lowest};
}}"""
        ),
        f"{_PREFIX}tess_round": (
            f"""float {_PREFIX}tess_round(float factor) {{
    {rounded.get(partitioning, "return factor;")}
}}"""
        ),
        f"{_PREFIX}tess_edge": (
            f"""float {_PREFIX}tess_edge(float factor) {{
    return factor > 1.0 ? factor : 1.0;
}}"""
        ),
        f"{_PREFIX}tess_scale": (
            f"""float {_PREFIX}tess_scale(float scale) {{
    return scale > 0.0 ? min(scale, 1.0) : 0.0;
}}"""
        ),
    }


def _reduced(reduction, factors):
    """The average, least or greatest of ``factors``, in the order in which DXC combines them."""
    if reduction == "Avg":
        weight = {2: "0.5", 3: "(1.0 / 3.0)", 4: "0.25"}[len(factors)]
        pairs = [" + ".join(factors[at : at + 2]) for at in range(0, len(factors), 2)]
        return f"({' + '.join(f'({pair})' for pair in pairs)}) * {weight}"
    function = reduction.lower()
    pairs = [
        f"{function}({factors[at]}, {factors[at + 1]})"
        for at in range(0, len(factors) - 1, 2)
    ]
    pairs += factors[len(factors) - len(factors) % 2 :]
    return pairs[0] if len(pairs) == 1 else f"{function}({pairs[0]}, {pairs[1]})"


def _definition(name, partitioning):
    clamped, rounded = f"{_PREFIX}tess_clamp", f"{_PREFIX}tess_round"
    if name == _ISOLINE:
        return f"""void {_OUT_PREFIX}{name}(float detail, float density, out float roundedDetail, out float roundedDensity) {{
    roundedDetail = {rounded}({clamped}(detail));
    roundedDensity = {rounded}({clamped}(density));
}}"""
    found = _FUNCTION.fullmatch(name)
    shape, reduction = found["shape"], found["reduction"]
    lanes = "xyz" if shape == "Tri" else "xyzw"
    edges, inside = f"vec{len(lanes)}", "float" if shape == "Tri" else "vec2"
    scale = "vec2" if shape == "2DQuad" else "float"
    axes = ("xy", "zw") if shape == "2DQuad" else (lanes,)
    odd = partitioning == "fractional_odd"
    lines = [
        f"rounded = {edges}({', '.join(f'{rounded}({clamped}(raw.{lane}))' for lane in lanes)});",
        f"{edges} edge = {edges}({', '.join(f'{_PREFIX}tess_edge(raw.{lane})' for lane in lanes)});",
    ]
    for axis, group in enumerate(axes):
        factors = [f"edge.{lane}" for lane in group]
        part = f"scale.{'xy'[axis]}" if shape == "2DQuad" else "scale"
        lines.append(
            f"float inside{axis} = {clamped}({_reduced(reduction, factors)} * {_PREFIX}tess_scale({part}));"
        )
        if odd:
            unscaled = _reduced("Max" if reduction == "Max" else "Avg", factors)
            lines.append(
                f"if (inside{axis} < 3.0) {{ inside{axis} = min({clamped}({unscaled}), 3.0); }}"
            )
    if odd and shape == "2DQuad":
        lines += [
            "float common = min(max(inside0, inside1), 3.0);",
            "if (inside0 < 3.0) { inside0 = common; }",
            "if (inside1 < 3.0) { inside1 = common; }",
        ]
    values = [f"inside{axis}" for axis in range(len(axes))]
    if shape == "Quad":
        values *= 2
    ends = [f"{rounded}({value})" for value in values]
    if shape == "Tri":
        lines += [f"roundedInside = {ends[0]};", f"unrounded = {values[0]};"]
    else:
        lines += [
            f"roundedInside = vec2({', '.join(ends)});",
            f"unrounded = vec2({', '.join(values)});",
        ]
    body = "\n".join(f"    {line}" for line in lines)
    return (
        f"void {_OUT_PREFIX}{name}({edges} raw, {scale} scale, out {edges} rounded, out {inside} roundedInside, "
        f"out {inside} unrounded) {{\n{body}\n}}"
    )
