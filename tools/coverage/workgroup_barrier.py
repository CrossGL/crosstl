"""Check the workgroup word exchanged by WGSL, Slang and SPIR-V barrier probes."""

from __future__ import annotations

STORAGE = frozenset({"storageBarrier", "DeviceMemoryBarrierWithGroupSync"})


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
    published = tagged[threads // 2] ^ 1
    expected[:threads] = tagged ^ published
    if operation in STORAGE:
        if len(expected) <= threads:
            return None
        expected[threads] = published
        return expected, operation, threads + 1, "the published storage word"
    return expected, operation, threads, "the published workgroup word"


def _storage_cells(code, defined, threads):
    """Resolve both the store and load pointers to outp[threads]."""
    bindings = [
        t[1]
        for t in code
        if len(t) == 4 and t[0] == "OpDecorate" and t[2:] == ["Binding", "1"]
    ]
    if len(bindings) != 1:
        return None
    (output,) = bindings
    op, variable = defined.get(output, ("", []))
    if op != "OpVariable" or variable[1:] not in (["StorageBuffer"], ["Uniform"]):
        return None
    # DXC spells an SSBO as a BufferBlock in Uniform storage.
    storage = variable[1]
    layout = "BufferBlock" if storage == "Uniform" else "Block"
    op, pointer = defined.get(variable[0], ("", []))
    if op != "OpTypePointer" or len(pointer) != 2 or pointer[0] != storage:
        return None
    block = pointer[1]
    op, members = defined.get(block, ("", []))
    if op != "OpTypeStruct" or len(members) != 1:
        return None
    (array,) = members
    op, element = defined.get(array, ("", []))
    if op != "OpTypeRuntimeArray" or len(element) != 1:
        return None
    (word,) = element
    if defined.get(word) != ("OpTypeInt", ["32", "0"]) or any(
        line not in code
        for line in (
            ["OpDecorate", output, "DescriptorSet", "0"],
            ["OpDecorate", block, layout],
            ["OpMemberDecorate", block, "0", "Offset", "0"],
            ["OpDecorate", array, "ArrayStride", "4"],
        )
    ):
        return None

    # DXC and slangc select member zero and its element in one instruction.
    # The member index can be signed. The stored word must still be uint32.
    def constant(ident, index):
        op, args = defined.get(ident, ("", []))
        if op != "OpConstant" or len(args) != 2 or args[1] != str(index):
            return False
        return args[0] == word or (
            index == 0 and defined.get(args[0]) == ("OpTypeInt", ["32", "1"])
        )

    def access(bases, target, *indices):
        return {
            name
            for name, (op, args) in defined.items()
            if op in ("OpAccessChain", "OpInBoundsAccessChain")
            and len(args) == 2 + len(indices)
            and args[1] in bases
            and all(constant(i, n) for i, n in zip(args[2:], indices))
            and defined.get(args[0]) == ("OpTypePointer", [storage, target])
        }

    arrays = access({output}, array, 0)
    return access(arrays, word, threads) | access({output}, word, 0, threads)


def _workgroup_cells(defined):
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
    return {cell}


def _checked_read(steps, defined, cell):
    """Recognize rust-gpu's out-of-bounds return just before the load."""
    if len(steps) < 9:
        return steps
    check, merge, branch, yes, jump, no, leave, join, access = steps[-9:]
    if (
        len(access) != 6
        or access[0] != cell
        or access[2] != "OpInBoundsAccessChain"
        or len(check) != 6
        or check[2] != "OpULessThan"
        or check[4] != access[5]
        or len(merge) != 3
        or merge[0] != "OpSelectionMerge"
        or len(branch) != 4
        or branch[:2] != ["OpBranchConditional", check[0]]
        or yes != [branch[2], "=", "OpLabel"]
        or jump != ["OpBranch", merge[1]]
        or no != [branch[3], "=", "OpLabel"]
        or leave != ["OpReturn"]
        or join != [merge[1], "=", "OpLabel"]
    ):
        return steps
    # _storage_cells has already proved this access selects the published
    # word. The check must compare that index to the length of the same array.
    _, array = defined.get(access[4], ("", []))
    op, args = defined.get(check[5], ("", []))
    if len(array) != 3 or op != "OpArrayLength" or args[1:] != [array[1], "0"]:
        return steps
    return steps[:-9]


def _ordered(steps, defined, storage):
    barriers = []
    for step in steps:
        if step[2:3] in (["OpLoad"], ["OpAccessChain"]):
            continue
        if (step[0], len(step)) not in (
            ("OpControlBarrier", 4),
            ("OpMemoryBarrier", 3),
        ):
            return None
        operands = []
        for ident in step[1:]:
            op, args = defined.get(ident, ("", []))
            if op != "OpConstant" or len(args) != 2 or not args[1].isdecimal():
                return None
            operands.append(int(args[1]))
        barriers.append(operands)
    if not any(len(b) == 3 for b in barriers):
        # Memory fences alone do not wait for the publishing invocation.
        return False
    if len(barriers) == 1:
        execution, scope, semantics = barriers[0]
    elif storage and len(barriers) == 3:
        # Slang and rust-gpu bracket a workgroup rendezvous with two
        # device fences. Only the fences need to cover the storage buffer.
        before, control, after = barriers
        if (
            len(before) != 2
            or before != after
            or control not in ([2, 2, 0], [2, 2, 264])
        ):
            return None
        execution = control[0]
        scope, semantics = before
    else:
        return None
    # Workgroup execution with acquire-release or stronger ordering for
    # the affected memory. A broader device memory scope is also sufficient.
    if execution != 2 or scope not in (1, 2) or not semantics & (0x8 | 0x10):
        return None
    # UniformMemory covers StorageBuffer, WorkgroupMemory covers Workgroup.
    return bool(semantics & (0x40 if storage else 0x100))


def synchronized(
    assembly: str, defined: dict, threads: int, *, storage=False
) -> bool | None:
    """Inspect the scalar exchange emitted by lanes.collective_kernel.

    Initialization can add its own barrier. Follow the writer's branch to the
    block reading the word, and check only that block up to the read. Return
    None for layouts and control flow outside this direct store/load pattern.
    """
    from tests.conformance.interface import WorkgroupSizeUnread, _spirv_group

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
    cells = (
        _storage_cells(code, defined, threads) if storage else _workgroup_cells(defined)
    )
    if not cells:
        return None
    stores = [
        i
        for i, t in enumerate(code)
        if t[0] == "OpStore" and len(t) > 1 and t[1] in cells
    ]
    reads = [
        i
        for i, t in enumerate(code)
        if t[2:3] == ["OpLoad"] and len(t) > 4 and t[4] in cells
    ]
    if storage and len(stores) != 1:
        return None
    if not stores or len(reads) != 1 or reads[0] <= stores[-1] + 1:
        return None
    path = code[stores[-1] + 1 : reads[0]]
    branch = path[0]
    if len(branch) != 2 or branch[0] != "OpBranch":
        return None
    label = [branch[1], "=", "OpLabel"]
    if path.count(label) != 1:
        return None
    steps = path[path.index(label) + 1 :]
    if storage:
        steps = _checked_read(steps, defined, code[reads[0]][4])
    return _ordered(steps, defined, storage)
