"""Check the workgroup word exchanged by WGSL and Slang barrier probes."""

from __future__ import annotations


def reference(operation, names, data, threads, words, unwritten):
    """Lane threads // 2 writes its tagged input. All other output words stay guarded."""
    import numpy as np

    if names != ("uin",) or len(data) != 1:
        return None
    (source,) = data
    if source.ndim != 1 or source.dtype != np.uint32 or len(source) < threads:
        return None
    values = source[:threads]
    if np.any(values >= 16):
        return None
    tagged = values + 16 * np.arange(threads, dtype=np.uint32)
    expected = np.full(threads * words, unwritten, np.uint32)
    expected[:threads] = tagged ^ (tagged[threads // 2] ^ 1)
    return expected, operation, threads, "the published workgroup word"


def synchronized(assembly: str, defined: dict, threads: int) -> bool | None:
    """Inspect the scalar exchange emitted by lanes.collective_kernel.

    Initialization can add its own barrier. Follow the writer's branch to the
    block reading the word, and check only that block up to the read. Return
    None for layouts and control flow outside this direct store/load pattern.
    """
    from tests.conformance.interface import WorkgroupSizeUnread, _spirv_group

    cells = [
        (name, args[0])
        for name, (op, args) in defined.items()
        if op == "OpVariable" and args[1:2] == ["Workgroup"]
    ]
    if len(cells) != 1:
        return None
    ((cell, pointer),) = cells
    op, args = defined.get(pointer, ("", []))
    if op != "OpTypePointer" or len(args) != 2 or args[0] != "Workgroup":
        return None
    if defined.get(args[1]) != ("OpTypeInt", ["32", "0"]):
        return None

    # Debug lines can occur between any two operations in slangc output.
    code = []
    for line in assembly.splitlines():
        tokens = line.partition(";")[0].split()
        if not tokens or tokens[0] in ("OpLine", "OpNoLine"):
            continue
        if (
            tokens[2:3] == ["OpExtInst"]
            and len(tokens) >= 6
            and tokens[5].startswith("Debug")
        ):
            continue
        code.append(tokens)
    entries = [t for t in code if t[0] == "OpEntryPoint"]
    if len(entries) != 1 or len(entries[0]) < 4 or entries[0][1] != "GLCompute":
        return None
    try:
        if _spirv_group(assembly, entries[0][2]) != (threads, 1, 1):
            return None
    except WorkgroupSizeUnread:
        return None
    stores = [i for i, t in enumerate(code) if t[:2] == ["OpStore", cell]]
    reads = [i for i, t in enumerate(code) if t[2:3] == ["OpLoad"] and t[4:5] == [cell]]
    if not stores or len(reads) != 1 or reads[0] <= stores[-1] + 1:
        return None
    path = code[stores[-1] + 1 : reads[0]]
    branch = path[0]
    if len(branch) != 2 or branch[0] != "OpBranch":
        return None
    label = [branch[1], "=", "OpLabel"]
    if path.count(label) != 1:
        return None
    sync = []
    for step in path[path.index(label) + 1 :]:
        if step[0] == "OpControlBarrier" and len(step) == 4:
            sync.append(step[1:])
        elif step[2:3] not in (["OpLoad"], ["OpAccessChain"]):
            return None
    if not sync:
        return False
    if len(sync) != 1:
        return None

    constants = []
    for ident in sync[0]:
        op, args = defined.get(ident, ("", []))
        if op != "OpConstant" or len(args) != 2 or not args[1].isdecimal():
            return None
        constants.append(int(args[1]))
    execution, scope, semantics = constants
    # Workgroup execution with acquire-release or stronger ordering for
    # WorkgroupMemory. A broader device memory scope is also sufficient.
    if execution != 2 or scope not in (1, 2) or not semantics & (0x8 | 0x10):
        return None
    return bool(semantics & 0x100)
