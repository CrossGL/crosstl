"""The helper-invocation built-in value, which WGSL does not have.

GLSL reads it as ``gl_HelperInvocation``, HLSL as ``IsHelperLane()`` and Metal as
``simd_is_helper_thread()``; CrossGL spells it ``gl_HelperInvocation``. The built-in values of WGSL (WGSL section
13.3.1.1, "Built-in Inputs and Outputs") include no helper-invocation value, so writing the name unchanged yields a
module that fails validation. The generator refuses the translation and names the built-in instead.
"""

from __future__ import annotations

from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = [
    "HELPER_INVOCATION_NAME",
    "WGSLHelperInvocationError",
    "refuse_helper_invocation",
]

HELPER_INVOCATION_NAME = "gl_HelperInvocation"


class WGSLHelperInvocationError(TranslationDiagnostic):
    """A read of the helper-invocation built-in, which WGSL cannot express."""

    def __init__(self):
        self.missing_capabilities = ("wgsl.helper-invocation",)
        super().__init__(
            f"WGSL target has no built-in value for {HELPER_INVOCATION_NAME}: "
            "WGSL has no helper-invocation value",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-helper-invocation-unsupported",
        )


def refuse_helper_invocation(codegen, name):
    """Refuse a read of ``gl_HelperInvocation`` that no declaration of the shader names."""
    if name == HELPER_INVOCATION_NAME and not codegen.is_local_identifier(name):
        raise WGSLHelperInvocationError()
