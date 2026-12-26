"""The GLSL storage qualifier of a module- or stage-scope variable.

:func:`global_variable_qualifier` chooses the qualifier the GLSL generator writes before a global's type: its
explicit layout or interface prefix, ``shared`` for workgroup memory, ``const`` for a compile-time value, nothing for
a global private to each invocation (an HLSL ``static``, a Metal ``thread`` or a CrossGL global the program writes,
:mod:`.glsl_written_globals`) and ``uniform`` for a value the host sets and the shader only reads.
"""

from __future__ import annotations

__all__ = ["global_variable_qualifier"]

# Source qualifiers that name run-time storage, so a ``const`` beside them does not make a compile-time constant.
_RUNTIME_STORAGE_QUALIFIERS = frozenset(
    {
        "buffer",
        "device",
        "global",
        "groupshared",
        "in",
        "inout",
        "input",
        "out",
        "output",
        "shared",
        "storage",
        "threadgroup",
        "uniform",
        "workgroup",
    }
)
# GLSL storage qualifiers that cannot be combined with ``const``.
_PREFIX_STORAGE_QUALIFIERS = frozenset(
    {
        "in",
        "out",
        "shared",
        "taskPayloadSharedEXT",
        "rayPayloadEXT",
        "rayPayloadInEXT",
        "hitAttributeEXT",
        "hitObjectAttributeEXT",
        "callableDataEXT",
        "callableDataInEXT",
    }
)
_WORKGROUP_QUALIFIERS = frozenset({"shared", "groupshared", "workgroup", "threadgroup"})
_PRIVATE_QUALIFIERS = frozenset({"private", "static", "thread"})


def global_variable_qualifier(codegen, node):
    """The GLSL qualifier text, with a trailing space or empty, that ``codegen`` writes before the global ``node``."""
    qualifier_prefix = codegen.glsl_variable_qualifier_prefix(node)
    qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", []) or []}
    is_compile_time = (
        "const" in qualifiers or id(node) in codegen.glsl_compile_time_global_node_ids
    ) and not qualifiers & _RUNTIME_STORAGE_QUALIFIERS
    if qualifier_prefix:
        if is_compile_time and not (
            set(qualifier_prefix.split()) & _PREFIX_STORAGE_QUALIFIERS
        ):
            return f"const {qualifier_prefix} "
        return f"{qualifier_prefix} "

    if qualifiers & _WORKGROUP_QUALIFIERS:
        return "shared "
    if is_compile_time:
        return "const "
    if qualifiers & _PRIVATE_QUALIFIERS:
        # Static and thread-address-space globals are private to each invocation, which is what a GLSL global
        # without a storage qualifier is.
        return ""
    if id(node) in codegen.glsl_written_global_node_ids and not (
        codegen.type_contains_opaque_resource(getattr(node, "var_type", None))
    ):
        # A uniform is read-only (GLSL 4.60 section 4.3.5), so a global the program writes is private.
        return ""
    return "uniform "
