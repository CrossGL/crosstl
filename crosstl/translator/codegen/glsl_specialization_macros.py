"""Source-path values of GLSL specialization constants that have no default.

A specialization constant without a default (an MSL ``[[function_constant]]`` declared without a value) must be
given its value when the pipeline is created. GLSL's ``layout(constant_id)`` exists only when the shader is
compiled to SPIR-V (GLSL 4.60 section 4.4.5, GL_ARB_gl_spirv). A driver that compiles the source has no
specialization step, so the generated source reads the value from a macro the host defines after ``#version``,
the way OpenGL programs select shader variants. Without the macro the source stops at an ``#error`` that names it.
"""

from __future__ import annotations

__all__ = ["glsl_specialization_macro_name", "switched_off_constant_declaration"]

_PREFIX = "CROSSGL_SPECIALIZE_"


def glsl_specialization_macro_name(name: str) -> str:
    """The macro that supplies the source-path value of the specialization constant ``name``."""
    return _PREFIX + str(name)


def switched_off_constant_declaration(name, macro, metadata, reason) -> str:
    """Declare a boolean constant without a default whose value has to be false (:mod:`..semantics.switched_off_constants`).

    The host defines ``macro`` also when the shader is compiled to SPIR-V: a value given to a ``constant_id`` later could
    switch on what the program lacks. An array of a negative size stops the compilation when the value is true.
    """
    return (
        f"{metadata}#if !defined({macro})\n"
        f'#error "specialization constant {name} has no default: define {macro}"\n'
        "#endif\n"
        f"const bool {name} = bool({macro});\n"
        f"// {name} has to be false: {reason}.\n"
        f"int {name}_has_to_be_false[{name} ? -1 : 1];\n"
    )
