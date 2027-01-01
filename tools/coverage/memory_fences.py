"""Check HLSL, Slang and Rust barriers that a single invocation's zero store cannot reveal."""

import re

from . import rust_fences
from .model import VOID, Feature, Signature

_DEVICE = "DeviceMemoryBarrier"
_GROUP = "GroupMemoryBarrier"
_ALL = "AllMemoryBarrier"
_CGL = {
    _DEVICE: "memoryBarrierBuffer",
    _GROUP: "memoryBarrierShared",
    _ALL: "memoryBarrier",
}
GROUPS = {"hlsl": "intrinsics", "slang": "hlsl"}
PROFILES = {
    ("rust", "vulkan-lavapipe"): "SPIR-V from rust-gpu",
    ("hlsl", "vulkan-lavapipe"): "SPIR-V from dxc",
    ("slang", "vulkan-lavapipe"): "SPIR-V from slangc",
    ("hlsl", "d3d12-warp"): "signed DXIL from dxc",
}
# SPIR-V memory semantics. The device fence covers both storage buffers and images.
_UAV = 0x40 | 0x800
_SHARED = 0x100
_ACQUIRE = 2
_RELEASE = 4
_ACQUIRE_RELEASE = 8
_SEQUENTIALLY_CONSISTENT = 16
_REQUIRED = {_DEVICE: _UAV, _GROUP: _SHARED, _ALL: _UAV | _SHARED}
# slangc embeds the complete source in a multiline OpString.
_TEXT = re.compile(r';[^\n]*|"(?:\\.|[^"\\])*"', re.S)


def checked(language, group, name):
    if language == "rust":
        return group == "arch" and rust_fences.checked(name)
    return language in GROUPS and group == GROUPS[language] and name in _CGL


def applies(row):
    language, name = row.feature.language, row.feature.name
    if row.into or row.reference or row.direction not in ("input", "output"):
        return False
    if language == "rust":
        return rust_fences.applies(row.feature)
    return checked(language, row.feature.group, name) and row.feature == Feature(
        language,
        "function",
        name,
        Signature(VOID, ()),
        group=GROUPS[language],
        crossgl=_CGL[name],
    )


def unverified(role, operation, module):
    kind = "synchronization" if operation in rust_fences.CONTROL else "ordering"
    return f"{role} lacks verified {operation} {kind} before the store in {module}"


def reference(name, threads, words, untouched):
    import numpy as np

    expected = np.full(threads * words, untouched, dtype=np.uint32)
    expected[:threads] = 0
    return expected, name, threads, "zero marker after the barrier"


def _block(code, entry):
    """A validated function with a single basic block and one unconditional return."""
    body = []
    active = False
    for line in code:
        if not active:
            active = line[:3] == [entry, "=", "OpFunction"]
        elif line == ["OpFunctionEnd"]:
            if (
                body
                and body[-1] == ["OpReturn"]
                and sum(t[2:3] == ["OpLabel"] for t in body) == 1
            ):
                return body
            return None
        elif (body and body[-1] == ["OpReturn"]) or line[0] in {
            "OpBranch",
            "OpBranchConditional",
            "OpSwitch",
            "OpUnreachable",
            "OpKill",
            "OpReturnValue",
        }:
            return None
        else:
            body.append(line)
    return None


def _path(code, entry):
    # DXC wraps the actual entry in a call. Never credit a fence in an uncalled helper.
    path = _block(code, entry)
    if not path:
        return None
    calls = [(i, t) for i, t in enumerate(path) if t[2:3] == ["OpFunctionCall"]]
    if not calls:
        return path
    if len(calls) != 1 or len(calls[0][1]) != 6:
        return None
    index, call = calls[0]
    inner = _block(code, call[4])
    if (
        not inner
        or inner[0][2:3] != ["OpFunctionParameter"]
        or any(
            t[2:3] in (["OpFunctionCall"], ["OpFunctionParameter"]) for t in inner[1:]
        )
    ):
        return None
    # The wrapper passes its copy of the dispatch ID by address.
    parameter = inner[0][0]
    body = [
        [call[5] if part == parameter else part for part in step]
        for step in inner[1:-1]
    ]
    return path[:index] + body + path[index + 1 :]


def _constant(defined, ident):
    op, args = defined.get(ident, ("", []))
    if (
        op == "OpConstant"
        and len(args) == 2
        and args[1].isdecimal()
        and len(args[1]) <= 10
        and defined.get(args[0])
        in (("OpTypeInt", ["32", "0"]), ("OpTypeInt", ["32", "1"]))
    ):
        return int(args[1])
    return None


def _before_store(code, path, defined):
    """The only observable store is outp[GlobalInvocationId.x] in set 0, binding 1."""
    # Track the ID and its x component across straight-line loads and local copies.
    vectors = {
        t[1]
        for t in code
        if t[0] == "OpDecorate" and t[2:] == ["BuiltIn", "GlobalInvocationId"]
    }
    if len(vectors) != 1:
        return None
    lanes = set()
    stores = []
    for index, line in enumerate(path):
        # A different writer would need its own dispatch and address proof.
        opcode = line[2] if len(line) > 2 and line[1] == "=" else line[0]
        if opcode.startswith(("OpAtomic", "OpCopyMemory", "OpImageWrite")):
            return None
        if line[2:3] == ["OpLoad"] and len(line) == 5:
            for ids in (vectors, lanes):
                if line[4] in ids:
                    ids.add(line[0])
        elif (
            len(line) == 6
            and line[4] in vectors
            and (
                (line[2] == "OpCompositeExtract" and line[5] == "0")
                or (line[2] == "OpAccessChain" and _constant(defined, line[5]) == 0)
            )
        ):
            lanes.add(line[0])
        if line[0] != "OpStore":
            continue
        if len(line) != 3:
            return None
        op, args = defined.get(line[1], ("", []))
        if op == "OpVariable" and args[1:] == ["Function"]:
            for ids in (vectors, lanes):
                ids.discard(line[1])
                if line[2] in ids:
                    ids.add(line[1])
            continue
        if (
            op not in ("OpAccessChain", "OpInBoundsAccessChain")
            or len(args) != 4
            or _constant(defined, args[2]) != 0
            or args[3] not in lanes
        ):
            return None
        if ["OpDecorate", args[1], "Binding", "1"] not in code or [
            "OpDecorate",
            args[1],
            "DescriptorSet",
            "0",
        ] not in code:
            return None
        stores.append(index)
    return path[: stores[0]] if len(stores) == 1 else None


def spirv(assembly, name, *, native):
    """True proves ordering, False proves a missing or weaker fence, None means unknown."""
    if name not in _REQUIRED and not rust_fences.checked(name):
        return None
    assembly = _TEXT.sub(lambda m: "" if m[0].startswith(";") else '""', assembly)
    code = [t for line in assembly.splitlines() if (t := line.split())]
    defined = {t[0]: (t[2], t[3:]) for t in code if len(t) >= 3 and t[1] == "="}
    entries = [t for t in code if t[0] == "OpEntryPoint"]
    if len(entries) != 1 or len(entries[0]) < 4 or entries[0][1] != "GLCompute":
        return None
    entry = entries[0][2]
    if ["OpExecutionMode", entry, "LocalSize", "1", "1", "1"] not in code:
        return None
    if rust_fences.checked(name):
        return rust_fences.spirv(
            code, entry, defined, name, lambda arg: _constant(defined, arg)
        )
    path = _path(code, entry)
    before = _before_store(code, path, defined) if path else None
    if before is None:
        return None
    fences = []
    covered = 0
    one_sided = 0
    for line in before:
        if line[0] not in {"OpMemoryBarrier", "OpControlBarrier"}:
            continue
        if line[0] == "OpControlBarrier":
            if len(line) != 4 or _constant(defined, line[1]) != 2:
                return None
        elif len(line) != 3:
            return None
        scope, order = (_constant(defined, arg) for arg in line[-2:])
        if scope not in (1, 2) or order is None:
            return None
        fences.append((line[0], scope, order))
        if line[0] == "OpControlBarrier" and order == 0:
            # A rendezvous by itself provides no memory ordering.
            continue
        ordering = order & (
            _ACQUIRE | _RELEASE | _ACQUIRE_RELEASE | _SEQUENTIALLY_CONSISTENT
        )
        if ordering in (_ACQUIRE, _RELEASE):
            one_sided |= ordering
            continue
        if ordering not in (_ACQUIRE_RELEASE, _SEQUENTIALLY_CONSISTENT):
            return None
        # Workgroup scope suffices for shared memory only. Device scope includes it.
        covered |= order & (_UAV | _SHARED if scope == 1 else _SHARED)
    required = _REQUIRED[name]
    if native:
        return fences == [
            ("OpMemoryBarrier", 2 if name == _GROUP else 1, required | _ACQUIRE_RELEASE)
        ]
    if covered & required == required:
        return True
    # Neither an acquire nor a release alone suffices. A sequence containing
    # both needs a separate proof of ordering between the two sides.
    return None if one_sided == _ACQUIRE | _RELEASE else False
