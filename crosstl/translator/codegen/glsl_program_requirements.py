"""The extension directives and the ``#version`` line a rendered GLSL program needs, added once it is complete.

Each step reads the finished program text, so it sees every construct the stages, helpers and preludes wrote.
The ES conservative-depth and noperspective extensions are required before the version requirements are resolved, so that the
version resolution sees them among the enabled extensions.
"""

from __future__ import annotations

from .glsl_buffer_references import finish_buffer_reference_program
from .glsl_builtin_block_members import omit_implicit_es_builtin_blocks
from .glsl_builtin_extensions import require_builtin_extensions
from .glsl_device_memory import declare_device_memory
from .glsl_es_extensions import require_es_extensions
from .glsl_fragment_depth_layout import require_conservative_depth_extension
from .glsl_post_depth_coverage import require_post_depth_coverage_extension
from .glsl_shadow_lod import require_shadow_lod_extension

__all__ = ["finish_glsl_program_requirements"]


def finish_glsl_program_requirements(codegen, code: str) -> str:
    """``code`` with the extensions and the lowest ``#version`` that express what it uses."""
    es = codegen.glsl_version_is_es(getattr(codegen, "current_glsl_version_line", None))
    if es:
        # Redeclarations the implicit gl_PerVertex covers go first: the version and extensions are read from
        # what is left.
        code = omit_implicit_es_builtin_blocks(code)
    code = require_conservative_depth_extension(code, es)
    code = require_post_depth_coverage_extension(code, es)
    code = require_es_extensions(
        code,
        getattr(codegen, "GLSL_ES_VENDOR_EXTENSIONS", False),
        webgl=codegen.GLSL_TARGET_DISPLAY_NAME == "WebGL",
    )
    if getattr(codegen, "glsl_shadow_lod_extension_used", False):
        code = require_shadow_lod_extension(code)
    checked_program = code
    checked_extensions = codegen.current_glsl_extensions.copy()
    code = codegen.ensure_glsl_version_supports_generated_layouts(code)
    code = finish_buffer_reference_program(declare_device_memory(code))
    code = codegen.ensure_glsl_formatted_image_load_support(code)
    code = codegen.ensure_glsl_precise_support(code)
    code = require_builtin_extensions(
        code, getattr(codegen, "glsl_stage_builtin_extensions", ())
    )
    code = codegen.ensure_glsl_int64_support(code)
    # A second scan is redundant only when both inputs are unchanged. In particular, int64 support can enable
    # an extension already declared in the text, and ES precision defaults can change the text on the first scan.
    if (
        code == checked_program
        and codegen.current_glsl_extensions == checked_extensions
    ):
        return code
    # The steps above add extension directives, and glslang declares the built-ins of several extensions only from
    # a version of its own (:mod:`.glsl_extension_versions`), so the line is resolved again. Resolution only
    # raises, and a refusal it repeats is recorded once.
    return codegen.ensure_glsl_version_supports_generated_layouts(code)
