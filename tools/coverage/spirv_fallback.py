"""Transfer small DXC and slangc compute inputs from the Linux row to the Metal matrix.

macOS builds GLSL probes itself. The other compilers run on Linux, where the SPIR-V input
row already checks their assembly. The published row can be older than the matrix run, so
match the current source and compiler recipe, then assemble and validate the input again.
No verdict or translated source carries over.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from pathlib import Path

from . import lowering, probes, spirv_input, validators
from .model import Feature, Result

# Bound both the per-probe transfer and the size of the published input row.
MAX_BYTES = 16 * 1024
MAX_PROBES = 16
_ENTRY = re.compile(r'^\s*OpEntryPoint\s+(\w+)\s+%\w+\s+"([^"]+)"', re.M)


@cache
def _recipe(language: str) -> str:
    """Include the compiler pins and lowering options even on hosts without that compiler."""
    root = Path(__file__).resolve().parents[2]
    action = "install-linux-dxc" if language == "hlsl" else "install-slangc"
    files = (
        ".github/workflows/coverage.yml",
        ".github/actions/install-shader-validators/action.yml",
        f".github/actions/{action}/action.yml",
        "tools/coverage/lowering.py",
        "tools/coverage/spirv_input.py",
        "tools/coverage/validators.py",
    )
    try:
        content = b"\0".join((root / name).read_bytes() for name in files)
    except OSError:
        # A partial checkout cannot establish which compiler produced the input.
        return ""
    return hashlib.sha256(content).hexdigest()


def _identity(
    feature: Feature, language: str, version: str, assembly: str
) -> tuple[str, str]:
    recipe = _recipe(language)
    if not recipe or not isinstance(version, str) or not version:
        return "", ""
    try:
        probe = probes.build(replace(feature, language=language), language)
    except probes.ProbeError:
        return "", ""
    data = [
        feature.key,
        feature.group,
        feature.stage,
        language,
        version,
        recipe,
        probe.entry,
        probe.source,
        assembly,
    ]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest(), probe.entry


def _eligible(feature: Feature) -> str:
    if feature.language == "spirv" and feature.stage == "compute":
        language = spirv_input.source_language(feature)
        if language in spirv_input.FALLBACKS:
            return language
    return ""


def _bounded(assembly: str) -> bool:
    return (
        isinstance(assembly, str)
        and 0 < len(assembly) <= MAX_BYTES
        and assembly.isascii()
    )


def retain(results: list[Result]) -> dict[str, dict]:
    """Keep the original module of each accepted fallback probe, never its round trip."""
    kept = {}
    for result in results:
        if (
            result.direction != "input"
            or result.outcome != "supported"
            or not result.sources
        ):
            continue
        feature, assembly = result.feature, result.sources[0]
        language = _eligible(feature)
        if not language or not _bounded(assembly):
            continue
        version = validators.version(validators.TOOLS[language])
        digest, _ = _identity(feature, language, version, assembly)
        if digest:
            kept[feature.key] = {"assembly": assembly, "sha256": digest}
            if len(kept) >= MAX_PROBES:
                break
    return kept


def recover(
    feature: Feature, evidence: dict, versions: Mapping[str, str | None]
) -> probes.Probe | None:
    """Prefer the local compiler. Only a matching input that passes SPIRV-Tools may replace it."""
    language = _eligible(feature)
    if not language or lowering.can_lower(language):
        return None
    tool = validators.TOOLS[language]
    assembly = evidence.get("assembly")
    version = versions.get(tool)
    if not _bounded(assembly) or not version:
        return None
    digest, entry = _identity(feature, language, version, assembly)
    if not digest or evidence.get("sha256") != digest:
        return None
    if _ENTRY.findall(assembly) != [("GLCompute", entry)]:
        return None
    if not validators.available("spirv"):
        return None
    if not validators.validate("spirv", assembly, feature.stage, entry).accepted:
        return None
    return probes.Probe("spirv", assembly, entry, ".spvasm")
