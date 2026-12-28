"""Consume Rust's address conversions with a ray query, for compiler checks only.

The input words carry an address of the right type, but the harness never builds an
acceleration structure at that address. Never submit these probes to a device.
"""

from __future__ import annotations

from .model import Feature


def synthetic_address(feature: Feature) -> bool:
    return feature.language == "rust" and feature.name in {
        "AccelerationStructure::from_u64",
        "AccelerationStructure::from_vec",
    }


def query(language: str, handle: str) -> tuple[list[str], str]:
    """The initializer and observable operation for a handle that no storage buffer can hold."""
    if language == "rust":
        return [
            f"let scene = {handle};",
            "spirv_std::ray_query!(let mut query);",
            "unsafe { query.initialize(&scene, spirv_std::ray_tracing::RayFlags::NONE, "
            "255, Vec3::ZERO, 0.0, Vec3::Z, 1.0); }",
        ], "unsafe { query.proceed() }"
    return [
        "RayQuery<RAY_FLAG_NONE> query;",
        "RayDesc ray;",
        "ray.Origin = vec3(0.0, 0.0, 0.0);",
        "ray.TMin = 0.0;",
        "ray.Direction = vec3(0.0, 0.0, 1.0);",
        "ray.TMax = 1.0;",
        f"query.TraceRayInline({handle}, 0u, 255u, ray);",
    ], "query.Proceed()"
