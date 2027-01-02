"""Inspect the signed DXIL of HLSL barrier probes before WARP dispatch."""

from __future__ import annotations

import re

from . import workgroup_barrier

_ID = r"%[\w.]+"
_HANDLE = re.compile(
    rf"({_ID}) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding"
    r"\(i32 217, %dx\.types\.ResBind \{ i32 ([01]), i32 \2, i32 0, i8 1 \}, i32 \2, i1 false\)"
)
_VIEW = re.compile(
    rf"({_ID}) = call %dx\.types\.Handle @dx\.op\.annotateHandle"
    rf"\(i32 216, %dx\.types\.Handle ({_ID}), %dx\.types\.ResourceProperties \{{ i32 4108, i32 4 \}}\)"
)
_BUFFER = re.compile(
    rf"@dx\.op\.rawBuffer(Load|Store)\.i32\(i32 (?:139|140), %dx\.types\.Handle ({_ID}), "
    rf"i32 ({_ID}|\d+), i32 0, [^)]*i8 1, i32 4\)"
)
_SHARED = re.compile(
    rf"(load i32|store i32 {_ID}), i32 addrspace\(3\)\* (@[^,]+), align 4"
)
_WAIT = re.compile(
    r"^ *call void @dx\.op\.barrier\(i32 80, i32 ([0-9]{1,2})\)", re.MULTILINE
)
_FLAGGED_WAIT = re.compile(
    r"^ *call void @dx\.op\.barrierByMemoryType\(i32 244, i32 ([0-3]), i32 ([0-3])\)",
    re.MULTILINE,
)


def _paths(body, threads):
    """A single invocation publishes the words and all lanes join before the reads."""
    ids = re.findall(
        rf"({_ID}) = call i32 @dx\.op\.threadId\.i32\(i32 93, i32 0\)", body
    )
    branches = re.findall(r"^ *br (.+)$", body, re.MULTILINE)
    labels = re.findall(r"^; <label>:(\d+)\s", body, re.MULTILINE)
    if len(ids) != 1 or body.count("ret void") != 1:
        return None
    index = ids[0]
    compares = re.findall(
        rf"({_ID}) = icmp eq i32 {re.escape(index)}, ([0-9]{{1,10}})\b", body
    )
    if len(compares) != 1 or int(compares[0][1]) >= threads:
        return None
    # A changed writer is safe to dispatch. The reference checks its actual lane.
    condition = compares[0][0]
    blocks = re.split(r"^; <label>:\d+\s", body, flags=re.MULTILINE)
    if len(labels) == 2:
        writer, join = labels
        before, write, read = blocks
        other = join
    elif len(labels) == 3 and "@dx.op.barrier" not in body:
        # Without a wait, DXC can move the shared read into the non-writer
        # branch. These lanes still read the same word without synchronization.
        other, writer, join = labels
        before, early, write, read = blocks
        if f"br label %{join}" not in early:
            return None
        read = early + read
    else:
        return None
    branch = f"i1 {condition}, label %{writer}, label %{other}"
    jump = f"label %{join}"
    if branches != [branch] + [jump] * (len(labels) - 1):
        return None
    if (
        f"br {branch}" not in before
        or f"br {jump}" not in write
        or "ret void" not in read
    ):
        return None
    return index, before, write, read


def _entry(assembly: str, threads: int) -> str | None:
    # The conformance runner decodes the compiler bytes without newline translation.
    assembly = assembly.replace("\r\n", "\n")
    if re.findall(r"^; NumThreads=\(([^)]+)\)", assembly, re.MULTILINE) != [
        f"{threads},1,1"
    ]:
        return None
    bodies = re.findall(
        r"^define void @\w+\(\) \{(.*?)^}", assembly, re.MULTILINE | re.DOTALL
    )
    return bodies[0] if len(bodies) == 1 else None


def ordered(assembly: str, *, operation: str, native: bool) -> bool | None:
    """Check the single zero store's memory fences without requiring a rendezvous."""
    body = _entry(assembly, 1)
    if not body:
        return None
    body = "\n".join(line.partition(";")[0] for line in body.splitlines())
    if (
        body.count("ret void") != 1
        or not body.rstrip().endswith("ret void")
        or re.search(r"(?m)^\s*(?:br|switch|unreachable)\b", body)
    ):
        return None
    handles = _HANDLE.findall(body)
    views = _VIEW.findall(body)
    stores = list(_BUFFER.finditer(body))
    if (
        len(handles) != 1
        or handles[0][1] != "1"
        or len(views) != 1
        or views[0][1] != handles[0][0]
        or len(stores) != 1
    ):
        return None
    store = stores[0]
    ids = re.findall(
        rf"({_ID}) = call i32 @dx\.op\.threadId\.i32\(i32 93, i32 0\)", body
    )
    if len(ids) != 1 or store.groups() != ("Store", views[0][0], ids[0]):
        return None
    # Only creation, annotation, thread ID and the store may accompany the barriers.
    modes = [int(word) for word in _WAIT.findall(body)]
    if body.count("call ") != 4 + len(modes) or any(mode & ~15 for mode in modes):
        return None
    before = [int(word) for word in _WAIT.findall(body[: store.start()])]
    # BarrierMode 2 orders global UAVs and 8 orders groupshared memory. Local
    # UAV ordering (4) alone cannot replace a device-wide fence.
    required = {
        "AllMemoryBarrier": 10,
        "GroupMemoryBarrier": 8,
        "DeviceMemoryBarrier": 2,
    }.get(operation)
    if required is None:
        return None
    if native:
        return before == [required]
    mask = 0
    for mode in before:
        mask |= mode
    return mask & required == required


def synchronized(
    assembly: str, *, operation: str, threads: int, native: bool = False
) -> bool | None:
    """True orders both sides of the known exchange, False lacks its wait, None is unrecognized."""
    body = _entry(assembly, threads)
    if not body:
        return None
    flagged = operation == workgroup_barrier.FLAGGED
    if not flagged and operation not in workgroup_barrier.HLSL_BARRIERS:
        return None
    flow = _paths(body, threads)
    if not flow:
        return None
    index, before, write, read = flow
    # In DXIL, resource kind 12 with the UAV flag set (4096) is an RWStructuredBuffer.
    # Follow both four-byte views from their descriptors through annotateHandle.
    roots = dict(_HANDLE.findall(body))
    if sorted(roots.values()) != ["0", "1"] or body.count("@dx.op.createHandle") != 2:
        return None
    views = {handle: roots.get(root) for handle, root in _VIEW.findall(body)}
    flagged_waits = _FLAGGED_WAIT.findall(body) if flagged else []
    # An additional operation could touch the words outside the two known
    # paths. Only dispatch if every call is accounted for.
    if None in views.values() or body.count("call ") != (
        1
        + len(roots)
        + len(views)
        + len(_BUFFER.findall(body))
        + len(_WAIT.findall(body))
        + len(flagged_waits)
    ):
        return None

    def accesses(block):
        return [
            (op, views.get(handle), word) for op, handle, word in _BUFFER.findall(block)
        ]

    storage = operation in workgroup_barrier.STORAGE
    shared = operation != workgroup_barrier.DEVICE
    final = [("Store", "1", index)]
    if (
        accesses(before) != [("Load", "0", index)]
        or accesses(write) != ([("Store", "1", str(threads))] if storage else [])
        or accesses(read) != ([("Load", "1", str(threads))] if storage else []) + final
        or body.count("@dx.op.rawBuffer") != len(_BUFFER.findall(body))
    ):
        return None
    group_writes = _SHARED.findall(write)
    group_reads = _SHARED.findall(read)
    if body.count("addrspace(3)") != (2 if shared else 0):
        return None
    if shared and (
        len(group_writes) != 1
        or not group_writes[0][0].startswith("store ")
        or group_reads != [("load i32", group_writes[0][1])]
    ):
        return None
    # All emitted waits must precede both reads at the post-dominating join.
    first = min(
        pos
        for pos in (read.find("addrspace(3)"), read.find("@dx.op.rawBufferLoad"))
        if pos >= 0
    )
    if flagged_waits:
        if body.count("@dx.op.barrier") != 1 or not _FLAGGED_WAIT.search(read[:first]):
            return None
        # SM 6.8 needs both memory classes (UAV and groupshared) and both
        # semantics (group scope and group sync). Other flags are unrecognized.
        return flagged_waits == [("3", "3")]
    if flagged and native:
        return None
    # The HLSL round trip can lower the flag pair to AllMemoryBarrierWithGroupSync.
    waits = [int(value) for value in _WAIT.findall(read[:first])]
    if len(waits) != body.count("@dx.op.barrier") or any(mode > 15 for mode in waits):
        return None
    # DXIL BarrierMode: group sync = 1, global/local UAV = 2/4, shared = 8.
    if not any(mode & 1 for mode in waits):
        return False
    if len(waits) == 1:
        mask = waits[0]
    elif len(waits) == 3 and waits[0] == waits[2] and not waits[0] & 1:
        mask = waits[0] | waits[1]
    else:
        return None
    return (not shared or bool(mask & 8)) and (not storage or bool(mask & 6))
