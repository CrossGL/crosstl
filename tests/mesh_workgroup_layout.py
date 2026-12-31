"""Link Naga's mesh output as an implicitly laid out workgroup variable.

Naga's mesh extension uses a workgroup record for the vertex and primitive
arrays. Its SPIR-V 1.4 writer gives every array and record a buffer layout
(gfx-rs/wgpu#7696). Vulkan disallows that layout on ordinary Workgroup
variables. Never change a type that a buffer or another interface also uses.
"""

import re


def _tree(roots, members):
    seen = set()
    work = list(roots)
    while work:
        name = work.pop()
        if name not in seen:
            work.extend(members.get(name, ()))
            seen.add(name)
    return seen


def mesh_workgroup_layout(assembly):
    """Link one mesh module. Keep every instruction except private layout metadata."""
    if "SPV_KHR_workgroup_memory_explicit_layout" in assembly:
        return assembly
    members, pointers, variables, entries = {}, {}, [], []
    arrays, counts, blocks = set(), set(), set()
    for line in assembly.splitlines():
        words = line.split()
        if words[:1] == ["OpEntryPoint"]:
            entries.append(words)
        if words[:1] == ["OpDecorate"] and words[2] in ("Block", "BufferBlock"):
            blocks.add(words[1])
        if len(words) < 4 or words[1] != "=":
            continue
        result, _, opcode, *args = words
        if opcode == "OpTypeInt" and args == ["32", "0"]:
            counts.add(result)
        elif opcode == "OpTypeStruct":
            members[result] = args
        elif opcode == "OpTypeArray":
            arrays.add(result)
            members[result] = args[:1]
        elif opcode == "OpTypeRuntimeArray":
            members[result] = args[:1]
        elif opcode == "OpTypePointer":
            pointers[result] = args
        elif opcode == "OpVariable" and args[1] == "Workgroup":
            variables.append((result, args[0]))

    if len(entries) != 1 or entries[0][1] != "MeshEXT" or len(variables) != 1:
        return assembly
    variable, pointer = variables[0]
    if variable not in entries[0][4:]:
        return assembly
    space, root = pointers[pointer]
    # Naga bundles two fixed arrays and the two u32 counts passed to
    # OpSetMeshOutputsEXT. Leave other workgroup records to the validator.
    fields = members.get(root, ())
    if (
        space != "Workgroup"
        or len(fields) != 4
        or not set(fields[:2]) <= arrays
        or not set(fields[2:]) <= counts
        or "OpSetMeshOutputsEXT " not in assembly
    ):
        return assembly
    other = [t for storage, t in pointers.values() if storage != "Workgroup"]
    output = _tree([root], members)
    if output & blocks:
        return assembly
    local = output - _tree(other, members)
    # The WGSL mesh output consists of vectors, scalars, structures and arrays.
    # Match whole decoration instructions, including their numeric operands.
    layout = re.compile(
        r"\s*(?:OpMemberDecorate (%\d+) \d+ Offset|OpDecorate (%\d+) ArrayStride) \d+\s*"
    )
    keep = []
    for line in assembly.splitlines(keepends=True):
        found = layout.fullmatch(line)
        if not found or (found[1] or found[2]) not in local:
            keep.append(line)
    return "".join(keep)
