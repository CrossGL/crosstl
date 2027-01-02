"""Link fixed Naga workgroup arrays and records for Vulkan compute tests.

Naga 30 emits buffer layout decorations on ordinary workgroup variables
(gfx-rs/wgpu#7696). Vulkan forbids them there. A buffer can use the very
same member type, so retain its definition and give workgroup pointers a
separate type in that case. Leave all executable instructions alone.
"""

from tests.mesh_workgroup_layout import _tree


def _align(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def _layouts(lines):
    """Recognize the strides and offsets Naga emits for fixed workgroup types."""
    sizes, counts, layout = {}, {}, set()
    for line in lines:
        words = line.split()
        if len(words) < 3 or words[1] != "=":
            continue
        result, _, opcode, *args = words
        if opcode == "OpConstant" and len(args) == 2 and args[1].isdecimal():
            counts[result] = int(args[1])
        elif opcode == "OpTypeBool":
            # Naga represents local boolean tiles with ArrayStride 1.
            # Keep this representation confined to workgroup memory.
            sizes[result] = 1, 1
        elif (opcode == "OpTypeFloat" and args == ["32"]) or (
            opcode == "OpTypeInt" and args in (["32", "0"], ["32", "1"])
        ):
            sizes[result] = 4, 4
        elif (
            opcode in ("OpTypeVector", "OpTypeArray", "OpTypeMatrix")
            and args[0] in sizes
        ):
            size, align = sizes[args[0]]
            if opcode == "OpTypeVector":
                n = int(args[1])
                sizes[result] = n * size, (4 if n == 3 else n) * align
                continue
            stride = _align(size, align)
            if opcode == "OpTypeArray":
                layout.add(("OpDecorate", result, "ArrayStride", str(stride)))
                if args[1] not in counts:
                    continue
                n = counts[args[1]]
            else:
                n = int(args[1])
            sizes[result] = stride * n, align
        elif opcode == "OpTypeStruct" and args and all(a in sizes for a in args):
            offset = 0
            alignment = 1
            for index, member in enumerate(args):
                size, align = sizes[member]
                offset = _align(offset, align)
                layout.add(
                    ("OpMemberDecorate", result, str(index), "Offset", str(offset))
                )
                offset += size
                alignment = max(align, alignment)
            sizes[result] = _align(offset, alignment), alignment
    return layout


def implicit_tile_layout(assembly):
    if "SPV_KHR_workgroup_memory_explicit_layout" in assembly:
        return assembly
    lines = assembly.splitlines(keepends=True)
    members, pointers, decorations = {}, {}, {}
    variables, fixed, entries = set(), set(), set()
    for line in lines:
        words = line.split()
        if words[:1] == ["OpEntryPoint"]:
            if words[1] != "GLCompute":
                return assembly
            entries.add(words[2])
        elif words[:1] == ["OpExecutionMode"] and words[2] == "LocalSize":
            fixed.add(words[1])
        elif words[:1] in (["OpDecorate"], ["OpMemberDecorate"]):
            decorations.setdefault(words[1], set()).add(tuple(words))
        elif len(words) >= 4 and words[1] == "=":
            result, _, opcode, *args = words
            if opcode == "OpTypePointer":
                pointers[result] = args
            elif opcode == "OpVariable" and args[1] == "Workgroup":
                variables.add(args[0])
            elif opcode in ("OpTypeArray", "OpTypeRuntimeArray"):
                members[result] = args[:1]
            elif opcode == "OpTypeStruct":
                members[result] = args
    if not entries or (len(entries) > 1 and not entries <= fixed):
        return assembly
    roots = {pointers[p][1] for p in variables if pointers[p][0] == "Workgroup"}
    local = _tree(roots, members) & members.keys()
    if not local:
        return assembly
    # Keep every buffer and interface type, including descendants. Naga
    # can leave naturally laid out records behind when it inlines a helper.
    # Unknown aggregates cannot prove they are private.
    allowed = _layouts(lines)
    outside = {
        t for space, t in pointers.values() if space not in {"Workgroup", "Function"}
    }
    stack = _tree([t for space, t in pointers.values() if space == "Function"], members)
    for t in members.keys() - local - stack:
        if t not in decorations or not decorations[t] <= allowed:
            outside.add(t)
    shared = _tree(outside, members)
    local = _tree(roots - shared, members) & members.keys()
    if not local or any(decorations.get(t, set()) - allowed for t in local):
        return assembly
    shared &= local
    exclusive = local - shared

    # A workgroup array of records may share its element type with a buffer.
    # Clone only nested aggregates, leaving the outer type IDs (and hence
    # initializers and uses) intact. Numeric SPIR-V ids cannot clash with these.
    if shared and "%workgroup_" in assembly:
        return assembly
    clones = {t: "%workgroup_" + t[1:] for t in shared}
    result = []
    for line in lines:
        words = line.split()
        if tuple(words) in allowed and words[1] in exclusive:
            continue
        if clones and len(words) >= 4 and words[1] == "=":
            name, _, opcode, *args = words
            if name in clones:
                result.append(line)
                name = clones[name]
            elif name not in local and not (
                opcode == "OpTypePointer"
                and args[0] == "Workgroup"
                and args[1] in clones
            ):
                result.append(line)
                continue
            args = [clones.get(a, a) for a in args]
            line = " ".join((name, "=", opcode, *args)) + "\n"
        result.append(line)
    return "".join(result)
