"""OpenGL combined texture image unit binding limits for GLSL output.

OpenGL assigns each combined sampler uniform one texture image unit, and a fixed-size sampler array
``layout(binding = B) uniform sampler2D textures[N]`` consecutive units ``B`` through ``B + N - 1``
(GLSL 4.60 section 4.4.6, GLSL ES 3.10/3.20 section 4.4.5). Every bound unit must stay below
``gl_MaxCombinedTextureImageUnits`` (80 in desktop GLSL and glslang's default resource limits; 48 in
GLSL ES 3.10, section 7.3). Vulkan-only GLSL programs (ray tracing, mesh/task stages, buffer references,
or ``perprimitiveEXT``) bind a sampler array as one descriptor and are checked under Vulkan rules, so
the OpenGL unit ceiling does not apply to them.
"""

from __future__ import annotations

import re

from ..refusals import OpenGLRefusal

__all__ = [
    "OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS",
    "OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS",
    "opengl_combined_texture_image_units_limit",
    "validate_opengl_sampler_bindings",
]

OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS = 80
OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS = 48

_VULKAN_ONLY_EXTENSION = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+GL_EXT_(?:ray_query|ray_tracing|mesh_shader|buffer_reference2?)[ \t]*:"
    r"[ \t]*(?:require|enable)\b",
    re.M,
)
_PER_PRIMITIVE = re.compile(r"\bperprimitiveEXT\b")


def opengl_combined_texture_image_units_limit(codegen) -> int:
    """Guaranteed ``gl_MaxCombinedTextureImageUnits`` ceiling for ``codegen``'s active GLSL version."""
    version_line = getattr(codegen, "current_glsl_version_line", "")
    if (
        codegen.glsl_version_is_es(version_line)
        and (codegen.glsl_version_number(version_line) or 0) < 320
    ):
        return OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS
    return OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS


def _is_vulkan_only_glsl(codegen, ast, target_stage, code: str) -> bool:
    if _VULKAN_ONLY_EXTENSION.search(code) or _PER_PRIMITIVE.search(code):
        return True
    stage_names = codegen.glsl_stage_names(ast, target_stage)
    vulkan_only_stages = codegen.RAY_STAGE_NAMES | codegen.MESH_STAGE_NAMES
    return bool(stage_names and stage_names <= vulkan_only_stages)


def validate_opengl_sampler_bindings(codegen, ast, target_stage, code: str) -> None:
    """Refuse OpenGL GLSL texture/sampler bindings that reach or exceed ``gl_MaxCombinedTextureImageUnits``."""
    if not codegen.should_emit_resource_binding_layouts():
        return
    if _is_vulkan_only_glsl(codegen, ast, target_stage, code):
        return
    limit = opengl_combined_texture_image_units_limit(codegen)
    for record in getattr(codegen, "glsl_resource_binding_records", None) or ():
        if record.get("namespace") != "texture":
            continue
        binding = int(record["binding"])
        count = max(int(record.get("count") or 1), 1)
        end = binding + count
        if end <= limit:
            continue
        name = record.get("name") or record.get("glslName") or "<unnamed>"
        if count > 1:
            raise OpenGLRefusal(
                f"OpenGL GLSL cannot place sampler array '{name}' at texture "
                f"binding {binding}-{end - 1} ({count} units): unit {end - 1} "
                f"reaches or exceeds gl_MaxCombinedTextureImageUnits ({limit}); "
                f"reduce the array size or binding below {limit}, or target "
                "Vulkan SPIR-V"
            )
        raise OpenGLRefusal(
            f"OpenGL GLSL cannot place sampler '{name}' at texture binding "
            f"{binding}: binding reaches or exceeds "
            f"gl_MaxCombinedTextureImageUnits ({limit}); use a binding below "
            f"{limit}, or target Vulkan SPIR-V"
        )
