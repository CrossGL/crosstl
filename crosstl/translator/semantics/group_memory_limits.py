"""HLSL's ``[GroupSharedLimit(n)]``, which lets an entry point use more group memory than every device has.

Shader Model 6.10 needs the attribute for more than 32 KiB of ``groupshared`` memory. Vulkan, OpenGL, WebGPU and Metal
have no such statement: the device's own limit decides when the pipeline is created. HLSL output counts the memory
again (codegen/hlsl_group_memory_limits.py), since a translation may store values in other sizes.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["drop_group_memory_limits"]


def drop_group_memory_limits(program) -> None:
    """Remove the attribute from the entry points of ``program``."""
    if not isinstance(program, A.ShaderNode):
        return
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        entry = getattr(stage, "entry_point", None)
        attributes = getattr(entry, "attributes", None) or []
        kept = [
            attribute
            for attribute in attributes
            if str(getattr(attribute, "name", "")).lower() != "groupsharedlimit"
        ]
        if len(kept) < len(attributes):
            entry.attributes = kept
