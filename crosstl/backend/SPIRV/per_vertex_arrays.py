"""Per-vertex built-ins that a SPIR-V module declares as one array each, as the ``gl_in`` and ``gl_out`` blocks.

SPIR-V lets a tessellation or geometry stage declare what it reads of its input vertices either as an array of a
block with the built-ins as members, which glslang writes, or as one array for each built-in, which DXC and slangc
write (Vulkan specification, Built-In Variables: "Position", "PointSize", "ClipDistance", "CullDistance"). The same
holds for the vertices and primitives that a mesh stage writes, the ``gl_MeshVerticesEXT`` and
``gl_MeshPrimitivesEXT`` blocks (SPV_EXT_mesh_shader). CrossGL has the first form only. This pass rewrites the
arrays of one entry point into one block before the module is read.
"""

from __future__ import annotations

from .vertex_block_names import PRIMITIVE_NAMES, VERTEX_NAMES, name_vertex_blocks

# The built-ins of a vertex: the members of ``gl_PerVertex`` with the array levels each value has itself.
_LEVELS = {"Position": 0, "PointSize": 0, "ClipDistance": 1, "CullDistance": 1}
_MESH = "MeshEXT"
_MODELS = {"Geometry", "TessellationControl", "TessellationEvaluation", _MESH}
_LEVEL_ARRAYS = {"TessLevelOuter", "TessLevelInner"}
_CHAINS = {"OpAccessChain", "OpInBoundsAccessChain"}
_BLOCKS = {"Input": "gl_in", "Output": "gl_out"}
# The storage class and type name of each block.
_BLOCK_TYPES = {
    "gl_in": ("Input", "gl_PerVertex"),
    "gl_out": ("Output", "gl_PerVertex"),
    "gl_MeshVerticesEXT": ("Output", "gl_MeshPerVertexEXT"),
    "gl_MeshPrimitivesEXT": ("Output", "gl_MeshPerPrimitiveEXT"),
}


class _Module:
    """What the pass looks up in the declarations of a module."""

    def __init__(self, instructions):
        self.ids = {result for result, *_rest in instructions if result}
        self.defined = {
            result: (opcode, operands)
            for result, opcode, operands, _line in instructions
            if result
        }
        self.built_in = {}
        self.entries = {}
        for _result, opcode, operands, _line in instructions:
            if opcode == "OpDecorate" and operands[1:2] == ["BuiltIn"]:
                self.built_in[operands[0]] = operands[2]
            elif opcode == "OpEntryPoint" and operands[0] in _MODELS:
                for variable in operands[3:]:
                    self.entries.setdefault(variable, []).append(
                        (operands[0], operands[1], operands[2])
                    )

    def new_id(self, stem):
        name, count = f"%{stem}", 0
        while name in self.ids:
            count += 1
            name = f"%{stem}_{count}"
        self.ids.add(name)
        return name

    def element(self, type_id):
        """The element type and length of an array type, or ``(None, None)``."""
        opcode, operands = self.defined.get(type_id, (None, []))
        return tuple(operands[:2]) if opcode == "OpTypeArray" else (None, None)

    def per_vertex(self, variable):
        """``(block, length, type of one vertex's value)`` of a per-vertex array, else ``None``."""
        built_in = self.built_in.get(variable)
        levels = 0 if built_in in PRIMITIVE_NAMES else _LEVELS.get(built_in)
        opcode, operands = self.defined.get(variable, (None, []))
        if levels is None or opcode != "OpVariable" or variable not in self.entries:
            return None
        storage = operands[1]
        models = {entry[0] for entry in self.entries[variable]}
        if storage == "Output" and models == {_MESH}:
            block = (
                "gl_MeshPrimitivesEXT"
                if built_in in PRIMITIVE_NAMES
                else "gl_MeshVerticesEXT"
            )
        elif built_in in PRIMITIVE_NAMES or _MESH in models:
            return None
        elif storage == "Output" and models != {"TessellationControl"}:
            return None
        elif storage not in _BLOCKS:
            return None
        else:
            block = _BLOCKS[storage]
        array = self.defined[operands[0]][1][1]
        value, length = self.element(array)
        if value is None:
            return None
        inner = value
        for _level in range(levels):
            inner = self.element(inner)[0]
        if inner is None or self.element(inner)[0] is not None:
            return None
        return block, length, value


def _groups(module, instructions):
    """The per-vertex arrays by the entry points that use them, with their block and length."""
    groups = {}
    for result, opcode, _operands, _line in instructions:
        found = module.per_vertex(result) if opcode == "OpVariable" else None
        if found is not None:
            block, length, value = found
            key = (tuple(module.entries[result]), block, length)
            groups.setdefault(key, []).append((result, value))
    return groups


def _is_rewritable(instructions, variables):
    """Whether every use of the arrays is a load of the whole array or an access of an element."""
    for _result, opcode, operands, _line in instructions:
        used = variables.intersection(operands)
        if not used or opcode in {"OpName", "OpDecorate", "OpEntryPoint"}:
            continue
        if opcode == "OpLoad" or (
            opcode in _CHAINS
            and len(operands) > 2
            and not variables.intersection(operands[2:])
        ):
            continue
        if opcode == "OpStore" and operands[0] in variables and len(used) == 1:
            continue
        return False
    return True


class _Rewrite:
    """The module with each group of arrays as one array of blocks."""

    def __init__(self, module, instructions, groups):
        self.module = module
        self.instructions = instructions
        self.annotations = []
        self.places = {}
        self.blocks = {}
        self.uint = next(
            (
                result
                for result, opcode, operands, _line in instructions
                if opcode == "OpTypeInt" and operands == ["32", "0"]
            ),
            None,
        )
        self.new_uint = self.uint is None
        self.uint = self.uint or module.new_id("per_vertex_uint")
        self.constants = {}
        self.wholes = {}
        for (_entries, block, length), members in groups.items():
            self.block(block, length, members)

    def constant(self, value):
        if value not in self.constants:
            self.constants[value] = self.module.new_id(f"per_vertex_{value}")
        return self.constants[value]

    def block(self, name, length, members):
        module = self.module
        storage, type_name = _BLOCK_TYPES[name]
        struct = module.new_id(type_name)
        array = module.new_id(f"{type_name}_array")
        pointer = module.new_id(f"{type_name}_pointer")
        variable = module.new_id(name)
        # Vulkan's order of the members is free; glslang's is Position, PointSize, ClipDistance, CullDistance.
        order = [*_LEVELS, *PRIMITIVE_NAMES]
        members = sorted(members, key=lambda m: order.index(module.built_in[m[0]]))
        self.annotations += [
            (None, "OpName", [struct, type_name]),
            (None, "OpName", [variable, name]),
            (None, "OpDecorate", [struct, "Block"]),
        ]
        for index, (member, value) in enumerate(members):
            built_in = module.built_in[member]
            place = [struct, str(index)]
            self.annotations.append(
                (None, "OpMemberDecorate", [*place, "BuiltIn", built_in])
            )
            if built_in in PRIMITIVE_NAMES:
                member_name = PRIMITIVE_NAMES[built_in]
                self.annotations.append(
                    (None, "OpMemberDecorate", [*place, "PerPrimitiveEXT"])
                )
            else:
                member_name = VERTEX_NAMES[built_in]
            self.annotations.append((None, "OpMemberName", [*place, member_name]))
            self.places[member] = (
                variable,
                self.constant(index),
                storage,
                length,
                value,
            )
        self.blocks[members[0][0]] = [
            (struct, "OpTypeStruct", [value for _member, value in members]),
            (array, "OpTypeArray", [struct, length]),
            (pointer, "OpTypePointer", [storage, array]),
            (variable, "OpVariable", [pointer, storage]),
        ]

    def elements(self, variable):
        """The index constants of a whole array, and the pointer type of one element."""
        _block, _member, storage, length, value = self.places[variable]
        count = int(self.module.defined[length][1][1], 0)
        return [self.constant(n) for n in range(count)], (storage, value)

    def interface(self, operands):
        rest = []
        for operand in operands[3:]:
            name = self.places[operand][0] if operand in self.places else operand
            if name not in rest:
                rest.append(name)
        return [*operands[:3], *rest]

    def run(self):
        body, pointers = [], {}
        for result, opcode, operands, line in self.instructions:
            if opcode in {"OpName", "OpDecorate"} and operands[0] in self.places:
                continue
            if opcode == "OpEntryPoint":
                body.append((result, opcode, self.interface(operands), line))
            elif result in self.places:
                body += [(*new, line) for new in self.blocks.get(result, ())]
            elif opcode in _CHAINS and operands[1] in self.places:
                block, member, *_rest = self.places[operands[1]]
                chain = [operands[0], block, operands[2], member, *operands[3:]]
                body.append((result, opcode, chain, line))
            elif opcode == "OpLoad" and operands[1] in self.places:
                body += self.load(result, operands, line, pointers)
            elif opcode == "OpCompositeExtract" and operands[1] in self.wholes:
                vertex = self.wholes[operands[1]][int(operands[2], 0)]
                if len(operands) == 3:
                    body.append((result, "OpCopyObject", [operands[0], vertex], line))
                else:
                    part = [operands[0], vertex, *operands[3:]]
                    body.append((result, opcode, part, line))
            elif opcode == "OpStore" and operands[0] in self.places:
                body += self.store(operands, line, pointers)
            else:
                body.append((result, opcode, operands, line))
        return self.placed(body, pointers)

    def element_pointers(self, variable, line, pointers):
        block, member, *_rest = self.places[variable]
        indices, kind = self.elements(variable)
        if kind not in pointers:
            pointers[kind] = self.module.new_id("per_vertex_pointer")
        found = [self.module.new_id("per_vertex_place") for _index in indices]
        chains = [
            (place, "OpAccessChain", [pointers[kind], block, index, member], line)
            for place, index in zip(found, indices)
        ]
        return found, chains

    def load(self, result, operands, line, pointers):
        value = self.places[operands[1]][4]
        places, code = self.element_pointers(operands[1], line, pointers)
        loaded = [self.module.new_id("per_vertex_value") for _place in places]
        self.wholes[result] = loaded
        code += [
            (name, "OpLoad", [value, place], line)
            for name, place in zip(loaded, places)
        ]
        return [*code, (result, "OpCompositeConstruct", [operands[0], *loaded], line)]

    def store(self, operands, line, pointers):
        value = self.places[operands[0]][4]
        places, code = self.element_pointers(operands[0], line, pointers)
        for index, place in enumerate(places):
            part = self.module.new_id("per_vertex_value")
            extract = [value, operands[1], str(index)]
            code.append((part, "OpCompositeExtract", extract, line))
            code.append((None, "OpStore", [place, part], line))
        return code

    def placed(self, body, pointers):
        """``body`` with the new annotations before the first type and the new types before the first variable."""
        types = [(self.uint, "OpTypeInt", ["32", "0"])] if self.new_uint else []
        types += [
            (name, "OpConstant", [self.uint, str(value)])
            for value, name in self.constants.items()
        ]
        first_type = next(
            n for n, entry in enumerate(body) if entry[1].startswith("OpType")
        )
        first_block = next(
            n for n, entry in enumerate(body) if entry[0] in self.new_structs()
        )
        line = body[first_block][3]
        late = [
            (name, "OpTypePointer", [storage, value])
            for (storage, value), name in pointers.items()
        ]
        functions = next(n for n, entry in enumerate(body) if entry[1] == "OpFunction")
        return [
            *body[:first_type],
            *((*entry, line) for entry in self.annotations),
            *body[first_type:first_block],
            *((*entry, line) for entry in types),
            *body[first_block:functions],
            *((*entry, line) for entry in late),
            *body[functions:],
        ]

    def new_structs(self):
        return {block[0][0] for block in self.blocks.values()}


def _split_level_stores(instructions):
    """Stores of a whole array of tessellation levels, which slangc writes, as one store for each level."""
    module = _Module(instructions)
    pointers, body = {}, []
    uint = next(
        (
            result
            for result, (opcode, operands) in module.defined.items()
            if opcode == "OpTypeInt"
        ),
        None,
    )
    added = {}
    for result, opcode, operands, line in instructions:
        variable = operands[0] if opcode == "OpStore" else None
        if uint is None or module.built_in.get(variable) not in _LEVEL_ARRAYS:
            body.append((result, opcode, operands, line))
            continue
        array = module.defined[module.defined[variable][1][0]][1][1]
        value, length = module.element(array)
        if value not in pointers:
            pointers[value] = module.new_id("level_pointer")
        for index in range(int(module.defined[length][1][1], 0)):
            if index not in added:
                added[index] = module.new_id(f"level_{index}")
            place = module.new_id("level_place")
            part = module.new_id("level_value")
            chain = [pointers[value], variable, added[index]]
            body += [
                (place, "OpAccessChain", chain, line),
                (
                    part,
                    "OpCompositeExtract",
                    [value, operands[1], str(index)],
                    line,
                ),
                (None, "OpStore", [place, part], line),
            ]
    if not pointers:
        return instructions
    first = next(n for n, entry in enumerate(body) if entry[1] == "OpFunction")
    line = body[first][3]
    return [
        *body[:first],
        *(
            (name, "OpTypePointer", ["Output", value], line)
            for value, name in pointers.items()
        ),
        *(
            (name, "OpConstant", [uint, str(index)], line)
            for index, name in added.items()
        ),
        *body[first:],
    ]


def _plain_invocation_indices(instructions):
    """Indices that are ``InvocationId`` with its sign dropped, as ``InvocationId`` itself.

    GLSL lets a control stage write ``gl_out[gl_InvocationID]`` only, without a conversion (GLSL 4.60 section 4.3.6).
    """
    module = _Module(instructions)
    plain = {}
    for result, opcode, operands, _line in instructions:
        if opcode == "OpBitcast":
            source, loaded = module.defined.get(operands[1], (None, []))
            if source == "OpLoad" and module.built_in.get(loaded[1]) == "InvocationId":
                plain[result] = operands[1]
    if not plain:
        return instructions
    return [
        (
            result,
            opcode,
            (
                [*operands[:2], *(plain[i] if i in plain else i for i in operands[2:])]
                if opcode in _CHAINS
                else operands
            ),
            line,
        )
        for result, opcode, operands, line in instructions
    ]


def import_per_vertex_arrays(instructions):
    """``instructions`` with the per-vertex built-ins of each entry point in ``gl_in`` and ``gl_out`` blocks."""
    if not any(
        opcode == "OpEntryPoint" and operands[0] in _MODELS
        for _result, opcode, operands, _line in instructions
    ):
        return instructions
    instructions = name_vertex_blocks(
        _plain_invocation_indices(_split_level_stores(instructions))
    )
    module = _Module(instructions)
    groups = {
        key: members
        for key, members in _groups(module, instructions).items()
        if _is_rewritable(instructions, {member for member, _value in members})
    }
    if not groups:
        return instructions
    return _Rewrite(module, instructions, groups).run()
