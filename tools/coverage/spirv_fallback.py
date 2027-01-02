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
# The Mesa step also runs these specific translator checks after upload.
# Other files, node IDs and shell arguments stay in the recipe.
_READBACKS = {
    "Check SPIR-V interfaces and readbacks on lavapipe": (),
    "Check texture, image and counter readbacks on Mesa": (
        "tests/test_translator/test_private_view_writes.py",
        "tests/test_translator/test_union_buffer_lane_writes.py::test_concurrent_subword_updates_keep_every_lane_and_guard",
        "tests/test_translator/test_union_shared_byte_writes.py",
        "tests/test_translator/test_barrier_exits.py::test_the_invocations_that_stay_compute_what_they_did",
        "tests/test_translator/test_barrier_exits.py::test_pointers_formed_after_an_early_return_follow_their_index",
        "tests/test_translator/test_barrier_exits.py::test_partial_columns_keep_the_entire_group_at_the_barrier",
    ),
}
_PYTEST = "python -m tools.pytest_required -q -rs "
_NODE = r"tests/(?:coverage|conformance)/test_\w+\.py::test_\w+"
_SELECTOR = re.compile(rf"{_NODE}|'{_NODE}\[[\w-]+\]'", re.ASCII)


def _step(step: dict) -> dict:
    # Only the standalone readback test lists vary independently of the recipe.
    # Keep flags, shell expressions, step metadata and every other command intact.
    command = step.get("run", "")
    extra = _READBACKS.get(step.get("name"))
    if extra is not None and command.startswith(_PYTEST):
        separator = " --next-group -q -rs "
        groups = command[len(_PYTEST) :].split(separator)
        if all(
            item in extra or _SELECTOR.fullmatch(item)
            for group in groups
            for item in group.split(" ")
        ):
            # Keep the number of invocations and every flag in the recipe.
            return {**step, "run": [_PYTEST] + [separator] * (len(groups) - 1)}
    return step


def _workflow(raw: bytes) -> bytes:
    """Fingerprint the checked-out workflow, resolving aliases before omitting sibling jobs."""
    try:
        import yaml
    except ImportError:
        return raw

    class Loader(yaml.BaseLoader):
        def construct_scalar(self, node):
            # Actions may coerce an unquoted version such as 2026.20 to a number.
            value = super().construct_scalar(node)
            if node.style in ('"', "'"):
                return node.style + value + node.style
            return value

        # Keep 'on' as a string. Check even differently quoted keys for duplicates.
        def construct_mapping(self, node, deep=False):
            keys = {key.value for key, _ in node.value}
            if len(keys) != len(node.value) or "<<" in keys:
                raise ValueError
            return super().construct_mapping(node, deep=deep)

    try:
        workflow = yaml.load(raw, Loader=Loader)
        jobs = workflow["jobs"].copy()
        linux = jobs["linux"]
        if (
            "needs" in jobs["plan"]
            or "needs" in linux
            or jobs["metal"].get("needs") != "plan"
        ):
            return raw
        for name in ("compute", "rust", "d3d12"):
            jobs.pop(name, None)
        jobs["linux"] = {**linux, "steps": [_step(step) for step in linux["steps"]]}
        return b"workflow-v2\0" + json.dumps({**workflow, "jobs": jobs}).encode()
    except (
        yaml.YAMLError,
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        RecursionError,
    ):
        return raw


@cache
def _recipe(language: str) -> tuple[str, ...]:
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
        workflow, *tools = ((root / name).read_bytes() for name in files)
    except OSError:
        # A partial checkout cannot establish which compiler produced the input.
        return ()
    # Older reports bind the entire workflow byte for byte. Accept them only on that exact recipe.
    return tuple(
        hashlib.sha256(b"\0".join([text, *tools])).hexdigest()
        for text in dict.fromkeys((_workflow(workflow), workflow))
    )


def _identities(
    feature: Feature, language: str, version: str, assembly: str
) -> tuple[tuple[str, ...], str]:
    recipes = _recipe(language)
    if not recipes or not isinstance(version, str) or not version:
        return (), ""
    try:
        probe = probes.build(replace(feature, language=language), language)
    except probes.ProbeError:
        return (), ""
    header = [feature.key, feature.group, feature.stage, language, version]
    digests = tuple(
        hashlib.sha256(
            json.dumps([*header, recipe, probe.entry, probe.source, assembly]).encode()
        ).hexdigest()
        for recipe in recipes
    )
    return digests, probe.entry


def eligible(feature: Feature) -> str:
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
        language = eligible(feature)
        if not language or not _bounded(assembly):
            continue
        version = validators.version(validators.TOOLS[language])
        digests, _ = _identities(feature, language, version, assembly)
        if digests:
            kept[feature.key] = {"assembly": assembly, "sha256": digests[0]}
            if len(kept) >= MAX_PROBES:
                break
    return kept


def recover(
    feature: Feature, evidence: dict, versions: Mapping[str, str | None]
) -> probes.Probe | None:
    """Prefer the local compiler. Only a matching input that passes SPIRV-Tools may replace it."""
    language = eligible(feature)
    if not language or lowering.can_lower(language):
        return None
    return verify(feature, evidence, versions)


def verify(
    feature: Feature, evidence: dict, versions: Mapping[str, str | None]
) -> probes.Probe | None:
    """Check origin and assembly even for members of a batch we can rebuild locally."""
    language = eligible(feature)
    if not language:
        return None
    if not isinstance(evidence, dict) or not isinstance(versions, Mapping):
        return None
    tool = validators.TOOLS[language]
    assembly = evidence.get("assembly")
    version = versions.get(tool)
    if not _bounded(assembly) or not version:
        return None
    digests, entry = _identities(feature, language, version, assembly)
    if evidence.get("sha256") not in digests:
        return None
    if _ENTRY.findall(assembly) != [("GLCompute", entry)]:
        return None
    if not validators.available("spirv"):
        return None
    if not validators.validate("spirv", assembly, feature.stage, entry).accepted:
        return None
    return probes.Probe("spirv", assembly, entry, ".spvasm")
