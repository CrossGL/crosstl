"""Shader Model 6.9 hit objects, refused for the targets whose generators cannot declare them.

CrossGL spells the hit object of HLSL Shader Model 6.9 (DirectX Raytracing 1.2, "Shader Execution Reordering") the
way HLSL does, ``dx::HitObject``, and the DirectX generator writes the type and its static methods
(``dx::HitObject::MakeNop()``) back unchanged. Generators that do not lower them copied the HLSL spelling into
the target verbatim, which no other target compiler accepts. Slang has the type under another name
(:mod:`..codegen.slang_hit_objects`), GLSL and SPIR-V have ``hitObjectEXT`` (:mod:`.glsl_hit_objects`), and Metal
output declares a structure (:mod:`..codegen.metal_hit_objects`).
:func:`refuse_hit_objects` refuses the other targets with
:class:`HitObjectUnsupportedError` before generation.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions

__all__ = [
    "HIT_OBJECT_TARGETS",
    "HitObjectUnsupportedError",
    "declare_hit_objects_locally",
    "hit_object_transform_type",
    "names_hit_object",
    "refuse_hit_objects",
]

HIT_OBJECT_TYPE = "dx::HitObject"
# Targets that have hit objects: the Direct3D generators, CrossGL itself and those with a lowering of their own.
HIT_OBJECT_TARGETS = frozenset(
    {
        "metal",
        "slang",
        "vulkan",
        "opengl",
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "cgl",
        "crossgl",
    }
)
# HLSL's 3x4 matrix is CrossGL's mat4x3. The names without a shape are Slang's, whose matrices are 4x3.
_TRANSFORM_TYPES = {
    f"Get{name}{shape}": kind
    for name in ("ObjectToWorld", "WorldToObject")
    for shape, kind in (("3x4", "mat4x3"), ("4x3", "mat3x4"), ("", "mat3x4"))
}


class HitObjectUnsupportedError(TranslationDiagnostic):
    """A Shader Model 6.9 hit object for a target whose generator cannot declare one."""

    def __init__(self, target, *, detail=None, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.hit-object",)
        super().__init__(
            f"{HIT_OBJECT_TYPE} (HLSL Shader Model 6.9 shader execution reordering) cannot be carried to {target}: "
            + (detail or "the target has no hit objects"),
            target=target,
            code=f"{CODE_PREFIX}{target}-hit-object-unsupported",
        )


def names_hit_object(node):
    """Whether this type or call names a DirectX hit object, even without a constructor."""
    if isinstance(node, A.NamedType):
        return node.name == HIT_OBJECT_TYPE
    if isinstance(node, A.FunctionCallNode):
        return str(call_name(node)).startswith(f"{HIT_OBJECT_TYPE}::")
    return False


def hit_object_transform_type(node):
    """CrossGL's type of the matrix that a hit object's method returns, named columns by rows, or ``None``."""
    method = getattr(getattr(node, "function", None), "member", None)
    return _TRANSFORM_TYPES.get(method) if isinstance(method, str) else None


def declare_hit_objects_locally(program, target) -> None:
    """Move a hit object of module scope into the one function that uses it.

    glslang gives a shader's local hit object the storage of a module variable; HLSL has no hit object there. One that
    several functions use stays where it is.
    """
    if str(target or "").lower() not in HIT_OBJECT_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    variables = {
        variable.name: variable
        for variable in program.global_variables or []
        if getattr(getattr(variable, "var_type", None), "name", None) == HIT_OBJECT_TYPE
    }
    if not variables:
        return
    users = {}
    for function in iter_functions(program):
        for node in function.walk():
            if isinstance(node, A.IdentifierNode) and node.name in variables:
                users.setdefault(node.name, {})[id(function)] = function
    for name, functions in users.items():
        if len(functions) != 1:
            continue
        (function,) = functions.values()
        variable = variables[name]
        program.global_variables.remove(variable)
        variable.attributes, variable.qualifiers = [], []
        function.body.statements.insert(0, variable)


def refuse_hit_objects(program, target) -> None:
    """Raise :class:`HitObjectUnsupportedError` for the first hit object ``target`` cannot declare."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return
    detail = None
    if target == "metal":
        from .metal_ray_dispatch import uses_metal_ray_pipeline

        if uses_metal_ray_pipeline(program):
            return
        detail = "a Metal hit object requires a ray tracing pipeline"
    elif target in HIT_OBJECT_TARGETS:
        return
    for node in program.walk():
        if names_hit_object(node):
            raise HitObjectUnsupportedError(
                target,
                detail=detail,
                source_location=getattr(node, "source_location", None),
            )
