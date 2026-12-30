"""Check GLSL memory fences whose absence does not change a one-invocation probe's zero store."""

import re
import tempfile
from pathlib import Path

from . import validators
from .model import VOID, Feature, Signature

GROUP = "shader-memory-control-functions"
UNKNOWN = "could not verify GLSL memory ordering in"
# A device fence covers the workgroup as well. Shared memory is local to one workgroup.
_KINDS = ("AtomicCounter", "Buffer", "Image", "Shared")
_ALL = frozenset(_KINDS)
_ORDERS = {
    "MemoryBarrier": _ALL | {"Group"},
    "GroupMemoryBarrier": frozenset({"Group", "Shared"}),
    **{f"MemoryBarrier{kind}": frozenset({kind}) for kind in _KINDS},
}
NAMES = frozenset(key[0].lower() + key[1:] for key in _ORDERS)


def applies(feature: Feature) -> bool:
    return (
        feature.language in {"glsl", "gles"}
        and feature.name in NAMES
        and feature == Feature(
            feature.language,
            "function",
            feature.name,
            Signature(VOID, ()),
            group=GROUP,
            crossgl=feature.name,
        )
    )


def compile_tree(source: str) -> validators.Verdict:
    """Use the same GL profile as validation, without enabling Vulkan or SPIR-V preprocessor paths."""
    command = validators.command("glslangValidator")
    if not command:
        return validators.Verdict(False)
    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-") as scratch:
        path = Path(scratch, "probe.comp")
        path.write_text(source, encoding="utf-8")
        try:
            return validators.run([*command, "-i", path.name], scratch)
        except OSError:
            return validators.Verdict(False)


def ordered(name: str, tree: str, *, native: bool) -> bool | None:
    """Only interpret the straight-line entry from these probes. Other trees prove neither loss nor retention."""
    if (
        not re.search(r"(?m)^Shader version: \d+$", tree)
        or "local_size = (1, 1, 1)" not in tree.splitlines()
    ):
        return None
    program, end, _ = tree.partition("\n0:?   Linker Objects")
    if not end:
        return None
    parts = re.split(r"(?m)^\d+:\d+  Function Definition: ", program)
    mains = [s for s in parts[1:] if s.startswith("main( ( global void)\n")]
    if len(mains) != 1:
        return None
    # glslang groups the local declaration, then emits a node per call and the final assignment.
    # Ignore other functions. An invocation of one here, a branch or a loop needs a different proof.
    statements = re.findall(r"(?m)^\d+:(?:\d+|\?)      (\S.*)$", mains[0])
    if (
        len(statements) < 2
        or statements[0] != "Sequence"
        or not re.fullmatch(
            r"move second child to first child \( temp (?:highp )?uint\)",
            statements[-1],
        )
        or "Function Call:" in mains[0]
    ):
        return None
    calls = []
    for step in statements[1:-1]:
        builtin = step.removesuffix(" ( global void)")
        if builtin not in _ORDERS or step == builtin:
            return None
        calls.append(builtin)
    required = name[0].upper() + name[1:]
    if native:
        return calls == [required]
    orders = set().union(*(_ORDERS[call] for call in calls))
    if _ALL <= orders:
        orders.add("Group")
    return _ORDERS[required] <= orders
