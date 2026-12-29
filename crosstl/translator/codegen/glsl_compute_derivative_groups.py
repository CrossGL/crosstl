"""The derivative group a GLSL compute, mesh or task stage declares.

GL_KHR_compute_shader_derivatives, and GL_NV_compute_shader_derivatives before it, let these stages say how their
invocations form quads:

- ``layout(derivative_group_quadsKHR) in;`` takes 2x2 blocks of the x and y dimensions, and needs both dimensions
  to be even;
- ``layout(derivative_group_linearKHR) in;`` takes four consecutive local invocation indices, and needs the
  invocation count to be a multiple of four.

Quad operations and derivatives read those quads, so a quad swap in an 8x8 workgroup reads a different invocation
under each group. A CrossGL stage that declares a group (the GLSL frontend keeps the source's layout) keeps it in
GLSL output, with the extension that declares it. GLSL output used to write the extension directive the source
enabled but drop the layout, which turned 2x2 quads into the default quads of four consecutive subgroup
invocations.

Both extensions apply to GLSL 4.50 and later; glslang declares the compute derivative functions from 4.50 only.
GLSL ES has neither, so ES output refuses a declared group, with one exception: the quads of the linear group are
the quads of a stage that declares none, so when the program takes no derivatives ES output leaves that layout out.
"""

from __future__ import annotations

from ..ast import FunctionCallNode
from .ast_walk import walk_ast_values
from .stage_utils import compute_local_size, normalize_stage_name, stage_matches

__all__ = [
    "DERIVATIVE_GROUP_EXTENSIONS",
    "compute_derivative_group_extension_lines",
    "compute_derivative_group_layouts",
    "declared_derivative_group",
    "stage_takes_derivatives",
]

DERIVATIVE_GROUP_EXTENSIONS = {
    "derivative_group_quadsKHR": "GL_KHR_compute_shader_derivatives",
    "derivative_group_linearKHR": "GL_KHR_compute_shader_derivatives",
    "derivative_group_quadsNV": "GL_NV_compute_shader_derivatives",
    "derivative_group_linearNV": "GL_NV_compute_shader_derivatives",
}
_COMPUTE_LIKE_STAGES = frozenset({"compute", "mesh", "task", "amplification", "object"})

# The CrossGL calls that take derivatives, explicitly or to choose a mipmap level.
_DERIVATIVE_CALLS = frozenset(
    {
        "dFdx",
        "dFdxCoarse",
        "dFdxFine",
        "dFdy",
        "dFdyCoarse",
        "dFdyFine",
        "ddx",
        "ddx_coarse",
        "ddx_fine",
        "ddy",
        "ddy_coarse",
        "ddy_fine",
        "fwidth",
        "fwidthCoarse",
        "fwidthFine",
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


def _takes_derivatives(ast):
    for node in walk_ast_values(ast):
        if isinstance(node, FunctionCallNode):
            callee = getattr(node, "function", None) or getattr(node, "name", None)
            if str(getattr(callee, "name", callee)) in _DERIVATIVE_CALLS:
                return True
    return False


def declared_derivative_group(codegen, stage_layout_qualifiers):
    """The derivative group layout that the stage's ``layout(...) in;`` qualifiers name, or None."""
    groups = []
    for entry in codegen.glsl_stage_layout_entries(stage_layout_qualifiers, "in"):
        name = str(getattr(entry, "name", "") or "")
        if name not in DERIVATIVE_GROUP_EXTENSIONS:
            continue
        if getattr(entry, "arguments", None):
            codegen.refuse_lowering(f"GLSL layout {name} does not take arguments")
        if name not in groups:
            groups.append(name)
    if len(groups) > 1:
        codegen.refuse_lowering(
            "a GLSL stage declares one derivative group; this one declares "
            + " and ".join(groups)
        )
    return groups[0] if groups else None


def _literal_size(execution_config):
    try:
        return tuple(
            int(str(value).strip()) for value in compute_local_size(execution_config)
        )
    except (TypeError, ValueError):
        return None


def _validate_group_size(codegen, group, size):
    x, y, z = size
    if "quads" in group and (x % 2 or y % 2):
        codegen.refuse_lowering(
            f"GLSL {group} needs even local_size_x and local_size_y; the workgroup is {x}x{y}x{z}, "
            "and changing it would change the dispatch"
        )
    if "linear" in group and (x * y * z) % 4:
        codegen.refuse_lowering(
            f"GLSL {group} needs a multiple of four invocations; the workgroup is {x}x{y}x{z}, "
            "and changing it would change the dispatch"
        )


def compute_derivative_group_layouts(codegen, ast):
    """The ``layout(derivative_group_*) in;`` lines of the emitted stages, under their stage guards.

    They stand before every function: a function that takes derivatives needs the layout declared above it.
    """
    code = ""
    for stage_type, stage in (getattr(ast, "stages", None) or {}).items():
        stage_name = normalize_stage_name(stage_type)
        if stage_name not in codegen.glsl_derivative_group_stages:
            continue
        group = declared_derivative_group(
            codegen, getattr(stage, "layout_qualifiers", None)
        )
        size = _literal_size(getattr(stage, "execution_config", None))
        if size is not None:
            _validate_group_size(codegen, group, size)
        code += codegen.wrap_stage_guard(f"layout({group}) in;\n", stage_name)
    return code


def stage_takes_derivatives(codegen):
    """Whether the stage being written may call ``dFdx`` and the other derivative functions."""
    stage = codegen.current_stage_entry_type
    return stage in (None, "fragment") or stage in codegen.glsl_derivative_group_stages


def compute_derivative_group_extension_lines(codegen, ast, target_stage=None):
    """The ``#extension`` lines of the derivative groups the emitted stages declare, unless the program enables them.

    glslang refuses the extension in a fragment stage of the same program, so each line stands under its stage's guard.
    ``codegen.glsl_derivative_group_stages`` keeps the stages that declare one, which may take derivatives.
    """
    codegen.glsl_derivative_group_stages = set()
    enabled = codegen.glsl_preprocessor_extensions(ast)
    lines = []
    for stage_type, stage in (getattr(ast, "stages", None) or {}).items():
        stage_name = normalize_stage_name(stage_type)
        if stage_name not in _COMPUTE_LIKE_STAGES or not stage_matches(
            target_stage, stage_name
        ):
            continue
        group = declared_derivative_group(
            codegen, getattr(stage, "layout_qualifiers", None)
        )
        if group is None or (
            codegen.glsl_es_target and "linear" in group and not _takes_derivatives(ast)
        ):
            continue
        codegen.glsl_derivative_group_stages.add(stage_name)
        extension = DERIVATIVE_GROUP_EXTENSIONS[group]
        line = codegen.wrap_stage_guard(
            f"#extension {extension} : require", stage_name
        ).rstrip("\n")
        if extension not in enabled and line not in lines:
            lines.append(line)
    return lines
