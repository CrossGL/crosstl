"""GLSL ES 3.x output: the ``gles`` target (``GLSLCodeGen(target_profile="gles")``).

The generator writes the GLSL that desktop output writes, with the language rules GLSL ES 3.00 to 3.20 add:

- no implicit conversions (ESSL 3.20 section 4.1.10): float built-ins called with integer arguments convert them
  (:mod:`.glsl_es_expression_forms`), and subgroup operands, buffer lengths and bit counts that meet a ``uint``
  are converted (:mod:`.glsl_subgroup_operands`);
- every image names its format (ESSL 3.20 section 4.4.7): one the source leaves to the bound view takes 32-bit
  channels;
- the vertex, fragment, compute (3.10), geometry and tessellation (3.20) stages exist; ray tracing, mesh and task
  stages are refused (see ``UNSUPPORTED_STAGE_NAMES``).

The ``#version`` line starts at ``#version 300 es`` and rises per construct (:mod:`.glsl_version_requirements`).
"""

import re

from ..semantics.glsl_es_block_arrays import select_block_array_elements
from ..semantics.glsl_es_level_clamps import lower_es_level_clamps
from ..semantics.glsl_es_level_queries import lower_es_level_queries
from ..semantics.glsl_es_shadow_offsets import lower_es_shadow_offsets
from ..semantics.glsl_es_stage_arrays import flatten_stage_arrays
from ..semantics.math_constants import lower_double_math_constants
from ..semantics.multisampled_images import read_multisampled_images
from ..semantics.one_dimensional_textures import widen_one_dimensional_textures
from ..semantics.overloaded_functions import rename_wide_overloads
from ..semantics.resource_shadows import rename_resource_shadows
from ..semantics.software_doubles import compute_doubles_in_integers
from ..semantics.typed_template_calls import (
    instantiate_typed_calls,
    names_doubles,
)
from ..semantics.webgl_interface_blocks import split_es_structure_varyings
from ..semantics.wide_integers import legalize_wide_integers
from ..semantics.wide_wave_reductions import lower_wide_waves
from .GLSL_codegen import GLSLCodeGen
from .glsl_es_expression_forms import GLSLESExpressionFormsMixin
from .glsl_es_varying_links import program_identifier_names
from .glsl_refusals import OpenGLLoweringRefused
from .glsl_target_builtins import ES_STENCIL_EXPORT, OPENGL_UNAVAILABLE_BUILTINS
from .glsl_unused_resources import without_unused_resources
from .hlsl_image_formats import CROSSGL_TEXEL_TYPES, texel_attribute
from .image_access_contracts import is_glsl_storage_image_type
from .sampler_pairs import combined_texture_type
from .stage_refusals import StageUnsupportedError
from .stage_utils import normalize_stage_name, requested_stage_name
from .wgsl_storage_texel_formats import image_component_kind

__all__ = ["GLSLESCodeGen"]

# The format qualifiers of ESSL 3.20 section 4.4.7.
_IMAGE_FORMATS = frozenset(
    {
        *("rgba32f", "rgba16f", "r32f", "rgba8", "rgba8_snorm"),
        *("rgba32i", "rgba16i", "rgba8i", "r32i"),
        *("rgba32ui", "rgba16ui", "rgba8ui", "r32ui"),
    }
)

# Texture and image types of desktop GLSL that ESSL 3.20 section 4.1.7 lacks, without the one-dimensional ones, which
# :func:`widen_one_dimensional_textures` has replaced.
_MISSING_RESOURCE_TYPE = re.compile(
    r"[iu]?(?:sampler|image)2DRect(?:Shadow)?|[iu]?image2DMS(?:Array)?"
)


def _refusal(construct, reason):
    return OpenGLLoweringRefused([f"GLSL ES {construct}: {reason}"])


class GLSLESCodeGen(GLSLESExpressionFormsMixin, GLSLCodeGen):
    """Generate GLSL ES 3.00, 3.10 or 3.20 from CrossGL, at the lowest version that expresses the program."""

    GLSL_ES_OUTPUT = True
    # A program variable named like a built-in function (``mod``) hides it and is then refused where it is read
    # (glslang: ``'mod' : undeclared identifier``), so every such name is renamed, as for WebGL 2.
    GLSL_RESERVES_BUILTIN_FUNCTION_NAMES = True
    # OpenGL ES extensions WebGL 2 lacks (:mod:`.glsl_es_extensions`).
    GLSL_ES_VENDOR_EXTENSIONS = True
    GLSL_UNAVAILABLE_BUILTINS = {
        **OPENGL_UNAVAILABLE_BUILTINS,
        "gl_FragStencilRefARB": ES_STENCIL_EXPORT,
    }
    webgl_program_identifier_names = frozenset()
    # GLSL ES has no double-precision types (ESSL 3.20 section 4.1), so the subgroup helper overloads stop at float.
    GLSL_WAVE_HELPER_VALUE_TYPES = tuple(
        value_type
        for value_type in GLSLCodeGen.GLSL_WAVE_HELPER_VALUE_TYPES
        if not value_type.startswith(("double", "dvec"))
    )
    # GL_EXT_ray_tracing extends GLSL 4.60 only. GL_EXT_mesh_shader names ESSL 3.20, but only Vulkan consumes it
    # (OpenGL ES has no EXT mesh pipeline), and glslang, the reference compiler, declares its built-ins for desktop
    # GLSL only: SetMeshOutputsEXT and gl_MeshVerticesEXT in mesh shaders, gl_LocalInvocationIndex and
    # gl_WorkGroupID in GLSL ES task shaders.
    UNSUPPORTED_STAGE_NAMES = frozenset(
        GLSLCodeGen.RAY_STAGE_NAMES | GLSLCodeGen.MESH_STAGE_NAMES
    )

    def generate_program(self, ast, target_stage=None):
        self.webgl_program_identifier_names = program_identifier_names(ast)
        self.validate_glsl_es_stages(ast, target_stage)
        read_multisampled_images(ast, "gles")
        widen_one_dimensional_textures(ast)
        lower_es_level_clamps(ast, "gles")
        lower_es_level_queries(ast)
        lower_es_shadow_offsets(ast)
        select_block_array_elements(ast, "gles")
        split_es_structure_varyings(ast)
        flatten_stage_arrays(ast, "gles")
        rename_wide_overloads(ast, "gles")
        if names_doubles(ast):
            instantiate_typed_calls(ast, "", "gles")
        lower_double_math_constants(ast, "gles")
        lower_wide_waves(ast, "gles")
        compute_doubles_in_integers(ast, "gles")
        if legalize_wide_integers(ast, "gles"):
            rename_resource_shadows(ast, "gles")
        ast = without_unused_resources(ast, self.lacks_glsl_es_type)
        return super().generate_program(ast, target_stage=target_stage)

    def lacks_glsl_es_type(self, node):
        """Whether ``node`` is a texture or an image whose type or format GLSL ES cannot declare."""
        name = combined_texture_type(
            self.map_type(self.resource_base_type(self.resource_node_type(node)))
        )
        if _MISSING_RESOURCE_TYPE.fullmatch(str(name or "")):
            return True
        texel = texel_attribute(node)
        return texel is not None and len(getattr(texel, "arguments", None) or []) > 1

    def validate_glsl_es_stages(self, ast, target_stage):
        """Refuse a ray tracing, mesh or task stage, which GLSL ES output cannot write."""
        requested = normalize_stage_name(requested_stage_name(target_stage))
        if requested:
            stages = {requested}
        else:
            stages = {
                normalize_stage_name(stage_type)
                for stage_type in getattr(ast, "stages", {}) or {}
            }
        unsupported = sorted(
            stage for stage in stages if stage in self.UNSUPPORTED_STAGE_NAMES
        )
        if unsupported:
            raise StageUnsupportedError(
                "opengl",
                "GLSL ES",
                unsupported,
                "GLSL ES has no ray tracing stages (GL_EXT_ray_tracing extends GLSL 4.60), and glslang declares "
                "the GL_EXT_mesh_shader built-ins of mesh and task shaders for desktop GLSL only",
            )

    def generate_expression(self, expr, is_main=False):
        es_form = self.glsl_es_expression_form(expr)
        if es_form is not None:
            return es_form
        return super().generate_expression(expr, is_main=is_main)

    def glsl_es_full_width_image_format(self, vtype, node):
        """The 32-bit format of an image whose source leaves the format to the bound view, as WGSL output takes it.

        A 32-bit channel holds every value of a narrower one. ESSL 3.20 has no two-channel format, so two
        components take the four-channel one. ``None`` for a normalized texel, whose channel width is unknown.
        """
        kind, components = image_component_kind(vtype.lower()), 4
        texel = texel_attribute(node)
        if texel is not None:
            arguments = [
                str(self.attribute_value_to_string(argument)).strip()
                for argument in getattr(texel, "arguments", None) or []
            ]
            shape = (
                CROSSGL_TEXEL_TYPES.get(arguments[0]) if len(arguments) == 1 else None
            )
            if shape is None or shape[0] != kind:
                return None
            components = shape[1]
        suffix = {"float": "f", "int": "i", "uint": "ui"}[kind]
        return f"{'r' if components == 1 else 'rgba'}32{suffix}"

    def glsl_unknown_image_format_qualifier(self, vtype, node):
        image_format = super().glsl_unknown_image_format_qualifier(vtype, node)
        if image_format is None:
            image_format = self.glsl_es_full_width_image_format(vtype, node)
        if image_format is not None:
            # The declaration names its format, so a load needs no GL_EXT_shader_image_load_formatted.
            self.glsl_formatted_image_load_names.discard(self.resource_node_name(node))
            self.glsl_formatted_image_load_names.discard(
                self.glsl_global_identifier_name(getattr(node, "name", None) or "")
            )
        return image_format

    def image_format_qualifier(self, vtype, node=None):
        image_format = super().image_format_qualifier(vtype, node)
        if image_format is None and is_glsl_storage_image_type(vtype):
            raise _refusal(
                f"image '{self.resource_node_name(node, '<unnamed>')}'",
                "GLSL ES declares every image with its format (ESSL 3.20 section 4.4.7), and the source leaves "
                "the format to the bound image",
            )
        if image_format is not None and image_format not in _IMAGE_FORMATS:
            raise _refusal(
                f"image '{self.resource_node_name(node, '<unnamed>')}'",
                f"GLSL ES has no image format {image_format} (ESSL 3.20 section 4.4.7)",
            )
        return image_format
