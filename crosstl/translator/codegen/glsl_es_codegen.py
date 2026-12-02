"""GLSL ES 3.x output: the ``gles`` target (``GLSLCodeGen(target_profile="gles")``).

The generator writes the GLSL that desktop output writes, with the language rules GLSL ES 3.00 to 3.20 add:

- no implicit conversions (ESSL 3.20 section 4.1.10): integer literals are written in the type the expression
  needs and float built-ins called with integer arguments convert them (:mod:`.glsl_es_expression_forms`);
- a storage image whose format is not ``r32f``, ``r32i`` or ``r32ui`` is ``readonly`` or ``writeonly`` (ESSL 3.20
  section 4.10), and every image names its format (section 4.4.7);
- the vertex, fragment, compute (3.10), geometry and tessellation (3.20) stages exist; ray tracing, mesh and task
  stages are refused (see ``UNSUPPORTED_STAGE_NAMES``).

The ``#version`` line starts at ``#version 300 es`` and rises per construct (:mod:`.glsl_version_requirements`).
"""

from ..ast import ArrayType
from .GLSL_codegen import GLSLCodeGen
from .glsl_es_expression_forms import GLSLESExpressionFormsMixin
from .glsl_es_varying_links import program_identifier_names
from .glsl_refusals import OpenGLLoweringRefused
from .glsl_target_builtins import OPENGL_UNAVAILABLE_BUILTINS
from .image_access_contracts import is_glsl_storage_image_type
from .stage_refusals import StageUnsupportedError
from .stage_utils import normalize_stage_name, requested_stage_name

__all__ = ["GLSLESCodeGen"]

# ESSL 3.20 section 4.10: images of these formats may be read and written; every other format is readonly or
# writeonly.
_READ_WRITE_IMAGE_FORMATS = frozenset({"r32f", "r32i", "r32ui"})
_IMAGE_READS = frozenset({"load"})
_IMAGE_WRITES = frozenset({"store"})


def _refusal(construct, reason):
    return OpenGLLoweringRefused([f"GLSL ES {construct}: {reason}"])


class GLSLESCodeGen(GLSLESExpressionFormsMixin, GLSLCodeGen):
    """Generate GLSL ES 3.00, 3.10 or 3.20 from CrossGL, at the lowest version that expresses the program."""

    GLSL_ES_OUTPUT = True
    GLSL_IMPLICIT_LITERAL_CONVERSIONS = False
    # A program variable named like a built-in function (``mod``) hides it and is then refused where it is read
    # (glslang: ``'mod' : undeclared identifier``), so every such name is renamed, as for WebGL 2.
    GLSL_RESERVES_BUILTIN_FUNCTION_NAMES = True
    # OpenGL ES extensions WebGL 2 lacks (:mod:`.glsl_es_extensions`).
    GLSL_ES_VENDOR_EXTENSIONS = True
    GLSL_UNAVAILABLE_BUILTINS = {
        **OPENGL_UNAVAILABLE_BUILTINS,
        "gl_FragStencilRefARB": (
            "GLSL ES has no stencil reference output (GL_ARB_shader_stencil_export extends desktop GLSL only)"
        ),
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
        return super().generate_program(ast, target_stage=target_stage)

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

    def local_variable_qualifier(self, node):
        # ESSL 3.20 section 4.3.3: a const local needs a constant initializer.
        qualifier = super().local_variable_qualifier(node)
        if qualifier.startswith("const ") and self.glsl_es_local_const_allowed(node):
            return qualifier
        self.glsl_es_constant_locals.discard(getattr(node, "name", None))
        return (
            qualifier[len("const ") :] if qualifier.startswith("const ") else qualifier
        )

    def image_format_qualifier(self, vtype, node=None):
        image_format = super().image_format_qualifier(vtype, node)
        if image_format is None and is_glsl_storage_image_type(vtype):
            raise _refusal(
                f"image '{self.resource_node_name(node, '<unnamed>')}'",
                "GLSL ES declares every image with its format (ESSL 3.20 section 4.4.7), and the source leaves "
                "the format to the bound image",
            )
        return image_format

    def resource_memory_qualifiers(self, node):
        qualifiers = super().resource_memory_qualifiers(node)
        access = self.glsl_es_image_access_qualifier(node, qualifiers)
        if access is None:
            return qualifiers
        return " ".join(part for part in (qualifiers, access) if part)

    def glsl_es_image_access_qualifier(self, node, qualifiers):
        """``readonly`` or ``writeonly`` for a storage image ESSL 3.20 section 4.10 requires it on, else ``None``.

        The program's image calls decide it: an image that is only loaded from or queried is ``readonly``, one that
        is only stored to is ``writeonly``. One that is both, or is passed to a function, cannot be declared.
        """
        if node is None or {"readonly", "writeonly"} & set(qualifiers.split()):
            return None
        vtype = self.resource_node_type(node)
        while isinstance(vtype, ArrayType):
            vtype = vtype.element_type
        mapped = self.map_resource_type_with_format(vtype, node)
        if not is_glsl_storage_image_type(mapped):
            return None
        name = self.resource_node_name(node, None)
        names = {name, getattr(node, "name", None)}
        if getattr(node, "name", None):
            names.add(self.glsl_global_identifier_name(node.name))
        usages = set()
        for candidate in names - {None}:
            usages |= self.glsl_image_usages.get(candidate, set())
        if self.image_format_qualifier(mapped, node) in _READ_WRITE_IMAGE_FORMATS:
            return None
        if usages <= _IMAGE_READS:
            return "readonly"
        if usages <= _IMAGE_WRITES:
            return "writeonly"
        raise _refusal(
            f"image '{name or '<unnamed>'}'",
            "an image whose format is not r32f, r32i or r32ui is readonly or writeonly (ESSL 3.20 section 4.10), "
            "and the program "
            + (
                "passes it to a function"
                if "call" in usages
                else "both reads and writes it"
            ),
        )
