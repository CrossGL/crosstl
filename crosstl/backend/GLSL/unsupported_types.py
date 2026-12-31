"""Check that each GLSL extension resource has a representation.

The source translator can import dense GL_ARM_tensors buffers. Reject
opaque resources and unsupported transfers before code generation so a
dropped declaration cannot leave undeclared identifiers in the output.
"""

from __future__ import annotations

from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["GLSLTypeUnsupportedError", "refuse_unsupported_glsl_types"]

# Type name -> (extension, what it declares).
_UNSUPPORTED = {"tensorARM": ("GL_ARM_tensors", "a tensor resource")}


class GLSLTypeUnsupportedError(TranslationDiagnostic):
    """A GLSL declaration of an extension type with no CrossGL representation."""

    def __init__(self, name, type_name, reason=None):
        extension, what = _UNSUPPORTED[type_name]
        self.type_name = type_name
        self.missing_capabilities = (f"opengl.import.{type_name}",)
        message = f"'{name}' is {what} ({type_name}, {extension})"
        super().__init__(
            (
                f"{message}: {reason}"
                if reason
                else f"{message}, which CrossGL cannot represent"
            ),
            target="cgl",
            code=f"{CODE_PREFIX}opengl-import-type-unsupported",
        )


def _base(type_text):
    return str(type_text or "").split("<", 1)[0].strip()


def refuse_unsupported_glsl_types(shader, *, tensor_buffers=False):
    """Raise :class:`GLSLTypeUnsupportedError` for the first declaration of an unsupported extension type."""
    for group in ("uniforms", "global_variables"):
        for declaration in getattr(shader, group, None) or []:
            base = _base(getattr(declaration, "vtype", None))
            if base == "tensorARM" and tensor_buffers and group == "uniforms":
                from .tensor_buffers import import_tensor_buffers

                import_tensor_buffers(shader)
                # Other extension declarations still need a representation.
                return refuse_unsupported_glsl_types(shader)
            if base in _UNSUPPORTED:
                raise GLSLTypeUnsupportedError(getattr(declaration, "name", "?"), base)
