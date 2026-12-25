"""GLSL's names for the blocks of per-vertex and per-primitive built-ins, whatever a module calls them.

A geometry, tessellation or mesh stage reaches the built-ins of a vertex through an array of a block whose members
have ``BuiltIn`` decorations. CrossGL knows these arrays by their GLSL names, ``gl_in``, ``gl_out``,
``gl_MeshVerticesEXT`` and ``gl_MeshPrimitivesEXT``. The names in a module say nothing (SPIR-V 1.6, section 3.52.2),
and a module without debug information has none, so they are given from the decorations here.
"""

from __future__ import annotations

__all__ = ["PRIMITIVE_NAMES", "VERTEX_NAMES", "name_vertex_blocks"]

VERTEX_NAMES = {
    name: f"gl_{name}"
    for name in ("Position", "PointSize", "ClipDistance", "CullDistance")
}
PRIMITIVE_NAMES = {
    "PrimitiveId": "gl_PrimitiveID",
    "Layer": "gl_Layer",
    "ViewportIndex": "gl_ViewportIndex",
    "CullPrimitiveEXT": "gl_CullPrimitiveEXT",
    "PrimitiveShadingRateKHR": "gl_PrimitiveShadingRateEXT",
}
_MESH = "MeshEXT"
_READERS = {"Geometry", "TessellationControl", "TessellationEvaluation"}


def _block_name(models, storage, built_ins):
    """The name of the array and of its block, or ``None`` for one that GLSL does not name."""
    vertex = built_ins <= VERTEX_NAMES.keys()
    if models == {_MESH} and storage == "Output":
        if vertex:
            return "gl_MeshVerticesEXT", "gl_MeshPerVertexEXT"
        if built_ins <= PRIMITIVE_NAMES.keys():
            return "gl_MeshPrimitivesEXT", "gl_MeshPerPrimitiveEXT"
    elif vertex and storage == "Input" and models <= _READERS:
        return "gl_in", "gl_PerVertex"
    elif vertex and storage == "Output" and models == {"TessellationControl"}:
        return "gl_out", "gl_PerVertex"
    return None


def _built_in_arrays(instructions):
    """``(variable, struct, storage class, {member: built-in}, execution models)`` of every array of such a block."""
    defined, members, models = {}, {}, {}
    for result, opcode, operands, _line in instructions:
        if opcode == "OpMemberDecorate" and operands[2:3] == ["BuiltIn"]:
            members.setdefault(operands[0], {})[operands[1]] = operands[3]
        elif opcode == "OpEntryPoint":
            for variable in operands[3:]:
                models.setdefault(variable, set()).add(operands[0])
        elif result and (opcode.startswith("OpType") or opcode == "OpVariable"):
            defined[result] = (opcode, operands)
    for variable, found in models.items():
        opcode, operands = defined.get(variable, (None, []))
        if opcode != "OpVariable":
            continue
        array, element = defined.get(defined[operands[0]][1][1], (None, []))
        if array == "OpTypeArray" and element[0] in members:
            yield variable, element[0], operands[1], members[element[0]], found


def name_vertex_blocks(instructions):
    """``instructions`` with GLSL's names on every array of a block of per-vertex or per-primitive built-ins."""
    names, member_names = {}, {}
    for variable, struct, storage, members, models in _built_in_arrays(instructions):
        found = _block_name(models, storage, set(members.values()))
        if found is None:
            continue
        names[variable], names[struct] = found
        known = {**VERTEX_NAMES, **PRIMITIVE_NAMES}
        for index, built_in in members.items():
            member_names[struct, index] = known[built_in]
    if not names:
        return instructions
    named, added = [], False
    for entry in instructions:
        _result, opcode, operands, line = entry
        if opcode == "OpName" and operands[0] in names:
            continue
        if opcode == "OpMemberName" and tuple(operands[:2]) in member_names:
            continue
        if not added and opcode in {"OpDecorate", "OpMemberDecorate"}:
            added = True
            named += [(None, "OpName", [*item], line) for item in names.items()]
            named += [
                (None, "OpMemberName", [struct, index, name], line)
                for (struct, index), name in member_names.items()
            ]
        named.append(entry)
    return named
