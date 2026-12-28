"""Stage inputs that WGSL has only in extensions of wgpu: barycentric weights, per-vertex values, draw and view index.

WGSL's specification has none of them (section 13.3.1.1). naga, the compiler of wgpu, takes

- ``@builtin(barycentric)`` and ``@builtin(barycentric_no_perspective)``, ``vec3<f32>`` fragment inputs, and
  ``@location(0) @interpolate(per_vertex) c: array<vec3<f32>, 3>``, the values the three vertices wrote, after
  ``enable wgpu_per_vertex;`` (wgpu feature ``SHADER_BARYCENTRICS``);
- ``@builtin(draw_index)``, a ``u32`` vertex input, after ``enable draw_index;`` (wgpu feature ``SHADER_DRAW_INDEX``);
- ``@builtin(view_index)``, a ``u32`` vertex and fragment input, without a directive (wgpu feature ``MULTIVIEW``);
- mesh and task stages (:mod:`..semantics.wgsl_mesh_stages`) after ``enable wgpu_mesh_shader;``;
- ray tracing stages (:mod:`..semantics.wgsl_ray_stages`) after ``enable wgpu_ray_tracing_pipeline;``.

A program that uses one names the extension at its top, so another WGSL compiler refuses it by that name.
"""

from __future__ import annotations

from .wgsl_ray_stages import RAY_INPUT_IDENTIFIERS, RAY_INPUT_TYPES
from .wgsl_stage_io import WGSLStageIOUnsupportedError

__all__ = [
    "RAY_PIPELINE_ENABLE_DIRECTIVE",
    "WGPU_INPUT_IDENTIFIERS",
    "WGPU_INPUT_SEMANTICS",
    "WGPU_INPUT_TYPES",
    "extension_input_directives",
]

WGPU_INPUT_IDENTIFIERS = {
    "gl_BaryCoordEXT": "barycentric",
    "gl_BaryCoordNV": "barycentric",
    "gl_BaryCoordNoPerspEXT": "barycentric_no_perspective",
    "gl_BaryCoordNoPerspNV": "barycentric_no_perspective",
    "gl_DrawID": "draw_index",
    "gl_DrawIDARB": "draw_index",
    "gl_ViewIndex": "view_index",
    **RAY_INPUT_IDENTIFIERS,
}
WGPU_INPUT_SEMANTICS = {
    "barycentric": "barycentric",
    "barycentric_coord": "barycentric",
    "sv_barycentrics": "barycentric",
    "barycentric_no_perspective": "barycentric_no_perspective",
    "draw_index": "draw_index",
    "view_index": "view_index",
    **{name.lower(): builtin for name, builtin in WGPU_INPUT_IDENTIFIERS.items()},
}
WGPU_INPUT_TYPES = {
    "barycentric": "vec3<f32>",
    "barycentric_no_perspective": "vec3<f32>",
    "draw_index": "u32",
    "view_index": "u32",
    **RAY_INPUT_TYPES,
}
RAY_PIPELINE_ENABLE_DIRECTIVE = "enable wgpu_ray_tracing_pipeline;"
# Text of a declaration that needs an extension; ``@`` starts nothing else in WGSL.
_DIRECTIVES = (
    ("@builtin(barycentric", "enable wgpu_per_vertex;"),
    ("@interpolate(per_vertex)", "enable wgpu_per_vertex;"),
    ("@builtin(draw_index)", "enable draw_index;"),
    ("@builtin(mesh_task_size)", "enable wgpu_mesh_shader;"),
    ("@builtin(primitive_count)", "enable wgpu_mesh_shader;"),
    ("@per_primitive", "enable wgpu_mesh_shader;"),
    *(
        (f"\n@{stage}\n", RAY_PIPELINE_ENABLE_DIRECTIVE)
        for stage in ("ray_generation", "closest_hit", "any_hit", "miss")
    ),
)


def extension_input_directives(lines):
    """The ``enable`` directives that the declarations in ``lines`` of WGSL need, in a fixed order."""
    text = "\n".join(lines)
    if (
        "@builtin(barycentric)" in text
        and "@builtin(barycentric_no_perspective)" in text
        and text.count("@fragment") == 1
    ):
        raise WGSLStageIOUnsupportedError(
            "WGSL target cannot read the perspective-correct and the linear barycentric weights in one fragment "
            "shader: naga, which has them, takes one of the two (extension wgpu_per_vertex)"
        )
    return list(
        dict.fromkeys(directive for use, directive in _DIRECTIVES if use in text)
    )
