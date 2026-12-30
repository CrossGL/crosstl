"""The shared vocabulary of inline ray queries.

CrossGL spells ray queries the DXR way: ``RayQuery<FLAGS>`` objects with
methods such as ``TraceRayInline``, ``Proceed`` and ``CommittedStatus``. The
GLSL importer also produces ``Initialize``, which takes the GLSL
``rayQueryInitializeEXT`` operands (origin, tMin, direction, tMax) in place of
a ``RayDesc``.

Ray flags and intersection kinds have the same values in DXR, GL_EXT_ray_query
and SPV_KHR_ray_query. Only their spellings differ, so each table row maps
one value to both spellings.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = (
    "GLSL_HIT_METHODS",
    "GLSL_QUERY_METHODS",
    "GLSL_SIGNED_INDICES",
    "RAY_QUERY_CONSTANTS",
    "canonical_ray_query_type",
    "RayQueryConstant",
    "glsl_ray_query_constant",
    "hlsl_ray_query_constant",
    "ray_flag_value",
    "ray_query_constant",
    "ray_query_result_type",
    "ray_query_type_flags",
)


@dataclass(frozen=True)
class RayQueryConstant:
    """One ray flag or intersection kind, with its DXR and GLSL spellings."""

    value: int
    hlsl: str
    glsl: str


# DXR (D3D12_RAY_FLAG_*, COMMITTED_STATUS, CANDIDATE_TYPE) against
# GLSL_EXT_ray_tracing / GLSL_EXT_ray_query section 7 built-in constants.
RAY_QUERY_CONSTANTS = (
    RayQueryConstant(0x0, "RAY_FLAG_NONE", "gl_RayFlagsNoneEXT"),
    RayQueryConstant(0x1, "RAY_FLAG_FORCE_OPAQUE", "gl_RayFlagsOpaqueEXT"),
    RayQueryConstant(0x2, "RAY_FLAG_FORCE_NON_OPAQUE", "gl_RayFlagsNoOpaqueEXT"),
    RayQueryConstant(
        0x4,
        "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH",
        "gl_RayFlagsTerminateOnFirstHitEXT",
    ),
    RayQueryConstant(
        0x8, "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER", "gl_RayFlagsSkipClosestHitShaderEXT"
    ),
    RayQueryConstant(
        0x10,
        "RAY_FLAG_CULL_BACK_FACING_TRIANGLES",
        "gl_RayFlagsCullBackFacingTrianglesEXT",
    ),
    RayQueryConstant(
        0x20,
        "RAY_FLAG_CULL_FRONT_FACING_TRIANGLES",
        "gl_RayFlagsCullFrontFacingTrianglesEXT",
    ),
    RayQueryConstant(0x40, "RAY_FLAG_CULL_OPAQUE", "gl_RayFlagsCullOpaqueEXT"),
    RayQueryConstant(0x80, "RAY_FLAG_CULL_NON_OPAQUE", "gl_RayFlagsCullNoOpaqueEXT"),
    RayQueryConstant(0x100, "RAY_FLAG_SKIP_TRIANGLES", "gl_RayFlagsSkipTrianglesEXT"),
    RayQueryConstant(
        0x200, "RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES", "gl_RayFlagsSkipAABBEXT"
    ),
    RayQueryConstant(0, "COMMITTED_NOTHING", "gl_RayQueryCommittedIntersectionNoneEXT"),
    RayQueryConstant(
        1, "COMMITTED_TRIANGLE_HIT", "gl_RayQueryCommittedIntersectionTriangleEXT"
    ),
    RayQueryConstant(
        2,
        "COMMITTED_PROCEDURAL_PRIMITIVE_HIT",
        "gl_RayQueryCommittedIntersectionGeneratedEXT",
    ),
    RayQueryConstant(
        0,
        "CANDIDATE_NON_OPAQUE_TRIANGLE",
        "gl_RayQueryCandidateIntersectionTriangleEXT",
    ),
    RayQueryConstant(
        1, "CANDIDATE_PROCEDURAL_PRIMITIVE", "gl_RayQueryCandidateIntersectionAABBEXT"
    ),
)

_BY_NAME = {
    name: constant
    for constant in RAY_QUERY_CONSTANTS
    for name in (constant.hlsl, constant.glsl)
}


def ray_query_constant(name) -> RayQueryConstant | None:
    """The ray flag or intersection kind spelled *name* in DXR or GLSL, or ``None``."""
    return _BY_NAME.get(str(name)) if name is not None else None


def hlsl_ray_query_constant(name) -> str | None:
    """The DXR spelling of the ray query constant *name*, or ``None``."""
    constant = ray_query_constant(name)
    return None if constant is None else constant.hlsl


def glsl_ray_query_constant(name) -> str | None:
    """The GLSL spelling of the ray query constant *name*, or ``None``."""
    constant = ray_query_constant(name)
    return None if constant is None else constant.glsl


def ray_query_type_flags(type_name) -> tuple[str, ...] | None:
    """The flag operands of ``RayQuery<A | B>``, ``()`` for none, ``None`` otherwise.

    Each operand is a DXR or GLSL ray flag name or an integer literal. Any
    other operand makes the result ``None``, so callers refuse the type instead
    of dropping a flag.
    """
    text = "".join(str(type_name).split())
    if text in {"RayQuery", "rayQuery", "rayQueryEXT"}:
        return ()
    if not (text.startswith("RayQuery<") and text.endswith(">")):
        return None
    # CrossGL renders a flag expression in parentheses: RayQuery<(A | B)>.
    inner = text[len("RayQuery<") : -1].replace("(", "").replace(")", "")
    operands = tuple(part for part in inner.split("|") if part)
    for operand in operands:
        if _flag_value(operand) is None:
            return None
    return operands


def ray_flag_value(operands) -> int | None:
    """The combined value of ray flag *operands*, or ``None`` if one is unknown."""
    value = 0
    for operand in operands:
        operand_value = _flag_value(operand)
        if operand_value is None:
            return None
        value |= operand_value
    return value


def _flag_value(operand) -> int | None:
    text = str(operand).strip()
    lowered = text.lower()
    try:
        return int(lowered.rstrip("u"), 0)
    except ValueError:
        pass
    constant = ray_query_constant(text)
    if constant is None or not text.upper().startswith(("RAY_FLAG_", "GL_RAYFLAGS")):
        return None
    return constant.value


_HIT_RESULT_TYPES = {
    "InstanceID": "uint",
    "InstanceIndex": "uint",
    "PrimitiveIndex": "uint",
    "GeometryIndex": "uint",
    "InstanceContributionToHitGroupIndex": "uint",
    "ObjectRayOrigin": "vec3",
    "ObjectRayDirection": "vec3",
    "TriangleBarycentrics": "vec2",
    "TriangleFrontFace": "bool",
    "ObjectToWorld": "mat4x3",
    "WorldToObject": "mat4x3",
    "ObjectToWorld3x4": "mat4x3",
    "WorldToObject3x4": "mat4x3",
}
_QUERY_RESULT_TYPES = {
    "Proceed": "bool",
    "CandidateType": "uint",
    "CommittedStatus": "uint",
    "CandidateProceduralPrimitiveNonOpaque": "bool",
    "CandidateTriangleRayT": "float",
    "CommittedRayT": "float",
    "RayFlags": "uint",
    "RayTMin": "float",
    "WorldRayOrigin": "vec3",
    "WorldRayDirection": "vec3",
}


def ray_query_result_type(operation) -> str | None:
    """The CrossGL type of a ray query method's value, or ``None`` when it has none or is not known."""
    name = str(operation)
    if name in _QUERY_RESULT_TYPES:
        return _QUERY_RESULT_TYPES[name]
    for hit in ("Candidate", "Committed"):
        if name.startswith(hit):
            return _HIT_RESULT_TYPES.get(name[len(hit) :])
    return None


def canonical_ray_query_type(type_name) -> str | None:
    """The CrossGL spelling ``RayQuery<FLAGS>`` of a ray query type, or ``None``.

    The flags keep their source spelling; an unrecognized flag operand is kept
    as written so the generators refuse it rather than lose it.
    """
    if not isinstance(type_name, str):
        return None
    text = " ".join(type_name.split())
    compact = text.replace(" ", "")
    if compact in {"RayQuery", "rayQuery", "rayQueryEXT"}:
        return "RayQuery<RAY_FLAG_NONE>"
    if not (compact.startswith("RayQuery<") and compact.endswith(">")):
        return None
    inner = compact[len("RayQuery<") : -1].replace("(", "").replace(")", "")
    operands = [part for part in inner.split("|") if part]
    if not operands:
        return "RayQuery<RAY_FLAG_NONE>"
    return "RayQuery<" + " | ".join(operands) + ">"


# GL_EXT_ray_query functions as methods of the query.
GLSL_QUERY_METHODS = {
    # TraceRayInline with the seven rayQueryInitializeEXT operands in place
    # of DXR's RayDesc.
    "rayQueryInitializeEXT": "TraceRayInline",
    "rayQueryProceedEXT": "Proceed",
    "rayQueryTerminateEXT": "Abort",
    "rayQueryGenerateIntersectionEXT": "CommitProceduralPrimitiveHit",
    "rayQueryConfirmIntersectionEXT": "CommitNonOpaqueTriangleHit",
    "rayQueryGetRayTMinEXT": "RayTMin",
    "rayQueryGetRayFlagsEXT": "RayFlags",
    "rayQueryGetWorldRayOriginEXT": "WorldRayOrigin",
    "rayQueryGetWorldRayDirectionEXT": "WorldRayDirection",
}
# The functions that return an ``int`` in GLSL_EXT_ray_query, where DXR's methods return a ``uint``.
GLSL_SIGNED_INDICES = frozenset(
    {
        "rayQueryGetIntersectionPrimitiveIndexEXT",
        "rayQueryGetIntersectionInstanceIdEXT",
        "rayQueryGetIntersectionGeometryIndexEXT",
        "rayQueryGetIntersectionInstanceCustomIndexEXT",
    }
)
# Functions that read the candidate or the committed hit, by their second argument.
GLSL_HIT_METHODS = {
    "rayQueryGetIntersectionTypeEXT": ("CandidateType", "CommittedStatus"),
    "rayQueryGetIntersectionPrimitiveIndexEXT": (
        "CandidatePrimitiveIndex",
        "CommittedPrimitiveIndex",
    ),
    # CrossGL follows HLSL: InstanceIndex is the instance's position in the
    # top-level structure, InstanceID its application-defined custom index.
    "rayQueryGetIntersectionInstanceIdEXT": (
        "CandidateInstanceIndex",
        "CommittedInstanceIndex",
    ),
    "rayQueryGetIntersectionGeometryIndexEXT": (
        "CandidateGeometryIndex",
        "CommittedGeometryIndex",
    ),
    "rayQueryGetIntersectionInstanceCustomIndexEXT": (
        "CandidateInstanceID",
        "CommittedInstanceID",
    ),
    "rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT": (
        "CandidateInstanceContributionToHitGroupIndex",
        "CommittedInstanceContributionToHitGroupIndex",
    ),
    "rayQueryGetIntersectionObjectRayOriginEXT": (
        "CandidateObjectRayOrigin",
        "CommittedObjectRayOrigin",
    ),
    "rayQueryGetIntersectionObjectRayDirectionEXT": (
        "CandidateObjectRayDirection",
        "CommittedObjectRayDirection",
    ),
    "rayQueryGetIntersectionTEXT": ("CandidateTriangleRayT", "CommittedRayT"),
    "rayQueryGetIntersectionBarycentricsEXT": (
        "CandidateTriangleBarycentrics",
        "CommittedTriangleBarycentrics",
    ),
    "rayQueryGetIntersectionFrontFaceEXT": (
        "CandidateTriangleFrontFace",
        "CommittedTriangleFrontFace",
    ),
    "rayQueryGetIntersectionTriangleVertexPositionsEXT": (
        "CandidateTriangleVertexPositions",
        "CommittedTriangleVertexPositions",
    ),
    "rayQueryGetIntersectionObjectToWorldEXT": (
        "CandidateObjectToWorld",
        "CommittedObjectToWorld",
    ),
    "rayQueryGetIntersectionWorldToObjectEXT": (
        "CandidateWorldToObject",
        "CommittedWorldToObject",
    ),
}
