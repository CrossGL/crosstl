"""Pointers into device memory (``PhysicalStorageBuffer``) in the SPIR-V importer.

A pointer of the ``PhysicalStorageBuffer`` storage class is a value, a 64-bit address the shader loads, stores, passes
and converts (SPIR-V 1.6 section 2.18, SPV_KHR_physical_storage_buffer). CrossGL's address type is a buffer reference:
``@buffer_reference(16) @buffer_layout(std430) struct Node { ... }`` declares a block, and a value of type ``Node`` is
the address of one (see ``crosstl/translator/semantics/buffer_references.py``).

SPIR-V gives one type to two things CrossGL tells apart: an address held as a value, and the place an access chain
selects inside the memory. :func:`import_device_pointers` rewrites a module's instructions so that they differ:

* a pointer to a ``Block`` structure that is only used through access chains becomes a reference to that structure,
  which is what glslang writes for ``layout(buffer_reference)``;
* any other pointer, ``T*`` of Slang and DXC, becomes a reference to a block that holds a ``T``, or an array of ``T``
  when ``OpPtrAccessChain`` moves the pointer. A load through the address selects that member first;
* an access chain gives a pointer type of its own, and one that is used as an address becomes the arithmetic on
  integers that computes it.

:func:`name_device_references` names the reference types once the structures have names, and
:func:`device_reference_attributes` gives the attributes and member offsets of each referenced block.
"""

from __future__ import annotations

from ...translator.codegen.glsl_block_layout import (
    SCALAR_BLOCK_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
)
from .block_layout_import import SpirvBlockLayoutUnsupportedError
from .buffer_memory_qualifiers import storage_block_memory_qualifiers
from .ray_tracing_import import SpirvInstructionUnsupportedError
from .storage_layout_import import device_block_layout
from .VulkanAst import FunctionCallNode

__all__ = [
    "DEVICE_REFERENCE",
    "device_reference_attributes",
    "import_device_pointers",
    "name_device_references",
]

DEVICE_REFERENCE = (
    "OpTypeDeviceReference"  # not an instruction of SPIR-V: the type this module writes
)

_STORAGE = "PhysicalStorageBuffer"
_CHAINS = {"OpAccessChain": 2, "OpInBoundsAccessChain": 2}
_MOVED_CHAINS = {"OpPtrAccessChain": 3, "OpInBoundsPtrAccessChain": 3}
_DEFAULT_ALIGNMENT = 16
# The operands (from 0, the result type included) that name memory rather than an address.
_MEMORY_OPERANDS = {
    "OpLoad": (1,),
    "OpStore": (0,),
    "OpCopyMemory": (0, 1),
    "OpAtomicStore": (0,),
    **{
        f"OpAtomic{name}": (1,)
        for name in (
            "Load Exchange CompareExchange CompareExchangeWeak IIncrement IDecrement IAdd ISub SMin UMin SMax UMax "
            "And Or Xor FAddEXT FMinEXT FMaxEXT FlagTestAndSet"
        ).split()
    },
}


class _Module:
    def __init__(self, instructions):
        self.instructions = instructions
        self.pointees = {}  # pointer type -> pointee type
        self.blocks = set()
        self.bound = set()  # the structures module variables hold
        self.strides = {}
        self.names = {}
        self.types = {}
        self.integers = {}  # constant -> value
        self.offsets = {}
        self.value_types = {}
        for result, opcode, operands, _line in instructions:
            if opcode == "OpTypePointer" and operands[0] == _STORAGE:
                self.pointees[result] = operands[1]
            elif opcode == "OpDecorate" and operands[1:2] == ["Block"]:
                self.blocks.add(operands[0])
            elif opcode == "OpDecorate" and operands[1:2] == ["ArrayStride"]:
                self.strides[operands[0]] = int(operands[2], 0)
            elif opcode == "OpMemberDecorate" and operands[2:3] == ["Offset"]:
                self.offsets[operands[0], int(operands[1], 0)] = int(operands[3], 0)
            elif opcode == "OpName":
                self.names[operands[0]] = operands[1]
            elif opcode == "OpConstant" and len(operands) == 2:
                try:
                    self.integers[result] = int(operands[1], 0)
                except ValueError:
                    pass
            if opcode.startswith("OpType") and result:
                self.types[result] = opcode, operands
            elif result and operands:
                self.value_types[result] = operands[0]
        for _result, opcode, operands, _line in instructions:
            if opcode == "OpVariable" and operands[1] != "Function":
                kind, pointer = self.types.get(operands[0], (None, ()))
                if kind == "OpTypePointer":
                    self.bound.add(pointer[1])


class _Import:
    def __init__(self, module):
        self.module = module
        self.header = []  # annotations of the types written here
        self.prelude = []  # types and constants that need no type of the module
        self.wrapped = (
            {}
        )  # pointer type -> whether its block holds an array of the pointee
        self.chains = {}  # access chain -> (address, indices from its block)
        self.alignments = {}
        self.output = []
        self.count = 0
        self.constants = {}
        self.known_constants = {}
        self.integers = {}  # (width, signed) -> the integer type written here

    def fresh(self, label="value"):
        self.count += 1
        return f"%crossgl_device_{label}_{self.count}"

    def constant(self, value, width=32, signed=False):
        """A constant declared before the first type of the module."""
        key = value, width, signed
        if key not in self.constants:
            type_id = self.integer_type(width, signed)
            constant = self.constants[key] = self.fresh("constant")
            self.prelude.append((constant, "OpConstant", [type_id, str(value)], 0))
            self.known_constants[constant] = value
        return self.constants[key]

    def integer_type(self, width, signed=False):
        key = width, signed
        if key not in self.integers:
            type_id = self.integers[key] = self.fresh("integer")
            operands = [str(width), str(int(signed))]
            self.prelude.append((type_id, "OpTypeInt", operands, 0))
            self.module.types[type_id] = "OpTypeInt", operands
        return self.integers[key]

    def pointer_type(self, value):
        """The device pointer type of ``value``, or ``None``."""
        type_id = self.module.value_types.get(value)
        return type_id if type_id in self.module.pointees else None

    def survey(self):
        """Find which pointers need a block of their own, and how aligned every address is."""
        pointees, value_types = self.module.pointees, self.module.value_types
        chains = set()
        self.held = set()  # the pointer types of values; any other only types places
        for pointer, pointee in pointees.items():
            if pointee not in self.module.blocks or pointee in self.module.bound:
                self.wrapped[pointer] = False
        for result, opcode, operands, _line in self.module.instructions:
            if opcode in _CHAINS or opcode in _MOVED_CHAINS:
                base = operands[1]
                pointer = self.pointer_type(base)
                if pointer is None:
                    continue
                moved = opcode in _MOVED_CHAINS
                if moved:
                    self.wrapped[pointer] = True
                    self.held.add(pointer)
                elif base not in chains and len(operands) == 2:
                    self.wrapped.setdefault(pointer, False)
                chains.add(result)
            if opcode.startswith("OpType") and result:
                self.held.update(pointees.keys() & set(operands))
            elif result not in chains and operands and operands[0] in pointees:
                self.held.add(operands[0])
            for position in _MEMORY_OPERANDS.get(opcode, ()):
                if position >= len(operands):
                    continue
                pointer = value_types.get(operands[position])
                if pointer in pointees and operands[position] not in chains:
                    self.wrapped.setdefault(pointer, False)
        for pointer, array in self.wrapped.items():
            if array and pointer not in self.module.strides:
                raise SpirvInstructionUnsupportedError(
                    "OpPtrAccessChain",
                    "moves a pointer whose type has no ArrayStride decoration",
                )

    def survey_alignment(self, address, operands):
        """Record the ``Aligned`` operand of an access whose address starts from ``address``."""
        pointer = self.pointer_type(address)
        if "Aligned" in operands:
            stated = int(operands[operands.index("Aligned") + 1], 0)
            least = self.alignments.get(pointer, stated)
            self.alignments[pointer] = min(least, stated)

    def place_type(self, pointer):
        return f"{pointer}_crossgl_place"

    def type_declarations(self, pointer, line):
        """The reference type that replaces ``pointer``, its block, and the type of a place in its memory."""
        pointee = self.module.pointees[pointer]
        place = (self.place_type(pointer), "OpTypePointer", [_STORAGE, pointee], line)
        if pointer not in self.held:
            return [place]
        block = pointee
        declarations = []
        if pointer in self.wrapped:
            name = self.module.names.get(pointee) or pointee.lstrip("%")
            block = f"{pointer}_crossgl_block"
            member = pointee
            if self.wrapped[pointer]:
                member = f"{pointer}_crossgl_array"
                stride = str(self.module.strides[pointer])
                self.header.append(
                    (None, "OpDecorate", [member, "ArrayStride", stride], line)
                )
                declarations.append((member, "OpTypeRuntimeArray", [pointee], line))
            self.header += [
                (None, "OpName", [block, f"{name}Pointer"], line),
                (None, "OpMemberName", [block, "0", "value"], line),
                (None, "OpMemberDecorate", [block, "0", "Offset", "0"], line),
            ]
            declarations.append((block, "OpTypeStruct", [member], line))
        declarations.append((pointer, DEVICE_REFERENCE, [block], line))
        return [*declarations, place]

    def memory(self, operand, line):
        """``operand`` as a place in memory: an address selects the member of its block first."""
        pointer = self.pointer_type(operand)
        if pointer is None or operand in self.chains:
            return operand
        place = self.fresh("place")
        self.select(place, pointer, operand, self.start(pointer), line)
        return place

    def chain(self, result, opcode, operands, line):
        base, indices = operands[1], list(operands[2:])
        pointer = self.pointer_type(base)
        self.module.value_types[result] = operands[0]
        if opcode in _MOVED_CHAINS:
            element = indices.pop(0)
            if base in self.chains and self.module.integers.get(element) != 0:
                root, path = self.chains[base]
                if self.last_stride(root, path) == self.module.strides[pointer]:
                    moved = self.sum(path[-1], element, line)
                    self.select(
                        result, operands[0], root, [*path[:-1], moved, *indices], line
                    )
                    return
                base = self.address(base, line)
            if base not in self.chains:
                indices = [self.constant(0), element, *indices]
        elif base not in self.chains:
            indices = [*self.start(pointer), *indices]
        root, path = self.chains.get(base, (base, []))
        self.select(result, operands[0], root, [*path, *indices], line)

    def select(self, result, pointer, root, path, line):
        """Emit the access chain that walks ``path`` from the block at the address ``root``."""
        self.chains[result] = root, path
        operands = [self.place_type(pointer), root, *path]
        self.output.append((result, "OpAccessChain", operands, line))

    def start(self, pointer):
        """The indices that lead from the block of an address to what the module's pointer points at."""
        if pointer not in self.wrapped:
            return []
        zero = self.constant(0)
        return [zero, zero] if self.wrapped[pointer] else [zero]

    def sum(self, left, right, line):
        """The sum of two indices, which an access chain reads as signed."""
        integers = self.module.integers
        total = self.integer(left)
        other = integers.get(right)
        if total is not None and other is not None:
            return self.constant(total + other, 32, signed=True)
        widths = [self.width(left), self.width(right)]
        type_id = self.integer_type(max(widths), signed=True)
        terms = []
        for operand, width in zip((left, right), widths):
            term = self.fresh()
            opcode = "OpBitcast" if width == max(widths) else "OpSConvert"
            self.output.append((term, opcode, [type_id, operand], line))
            terms.append(term)
        total = self.fresh()
        self.output.append((total, "OpIAdd", [type_id, *terms], line))
        self.module.value_types[total] = type_id
        return total

    def width(self, operand):
        _opcode, operands = self.module.types.get(
            self.module.value_types.get(operand), (None, ("32",))
        )
        return int(operands[0], 0)

    def address(self, operand, line):
        """``operand`` as an address: a place becomes the arithmetic that computes where it is."""
        if operand not in self.chains:
            return operand
        root, path = self.chains[operand]
        word = self.integer_type(64)
        total = self.fresh()
        self.output.append((total, "OpConvertPtrToU", [word, root], line))
        for index, stride in self.steps(root, path):
            constant = self.integer(index)
            if constant is None:
                wide, amount = self.fresh(), self.fresh()
                size = self.constant(stride, 64)
                self.output += [
                    (wide, "OpSConvert", [word, index], line),
                    (amount, "OpIMul", [word, wide, size], line),
                ]
            elif constant * stride:
                amount = self.constant(constant * stride % 2**64, 64)
            else:
                continue
            moved = self.fresh()
            self.output.append((moved, "OpIAdd", [word, total, amount], line))
            total = moved
        result = self.fresh()
        pointer = self.pointer_type(operand)
        self.output.append((result, "OpConvertUToPtr", [pointer, total], line))
        return result

    def integer(self, operand):
        return self.module.integers.get(operand, self.known_constants.get(operand))

    def steps(self, root, path):
        """``(index, stride)`` of each step of a path; a structure member is a constant 1 with its offset."""
        module, pointer = self.module, self.pointer_type(root)
        type_id, matrix_stride = module.pointees[pointer], None
        path = path[len(self.start(pointer)) - bool(self.wrapped.get(pointer)) :]
        if self.wrapped.get(pointer):
            yield path[0], module.strides[pointer]
            path = path[1:]
        for index in path:
            kind, operands = module.types.get(type_id, (None, ()))
            if kind == "OpTypeStruct":
                member = module.integers.get(index)
                offset = self.known(module.offsets.get((type_id, member)))
                yield self.constant(1), offset
                matrix_stride = self.matrix_stride(type_id, member)
                type_id = operands[member]
                continue
            if kind in {"OpTypeArray", "OpTypeRuntimeArray"}:
                stride = module.strides.get(type_id)
            elif kind == "OpTypeMatrix":
                stride = matrix_stride
            elif kind == "OpTypeVector":
                stride = int(module.types[operands[0]][1][0], 0) // 8
            else:
                stride = None
            yield index, self.known(stride)
            type_id = operands[0]

    def last_stride(self, root, path):
        """The bytes between the elements the last index of a path selects, or ``None`` for a member."""
        last = None
        for index, stride in self.steps(root, path):
            last = None if index == self.constant(1) else stride
        return last

    def matrix_stride(self, struct, member):
        """The bytes between columns of a matrix member, unknown when the rows are stored one after another."""
        stride = None
        for _result, opcode, operands, _line in self.module.instructions:
            if opcode == "OpMemberDecorate" and operands[:2] == [struct, str(member)]:
                if operands[2] == "RowMajor":
                    return None
                if operands[2] == "MatrixStride":
                    stride = int(operands[3], 0)
        return stride

    @staticmethod
    def known(value):
        if value is None:
            raise SpirvInstructionUnsupportedError(
                "OpAccessChain",
                "is used as an address in device memory, but the module does not state the layout it steps through",
            )
        return value

    def root(self, operand):
        return self.chains[operand][0] if operand in self.chains else operand

    def run(self):
        self.survey()
        for result, opcode, operands, line in self.module.instructions:
            if opcode == "OpDecorate" and operands[0] in self.module.pointees:
                operands = [self.place_type(operands[0]), *operands[1:]]
            if opcode == "OpTypePointer" and result in self.module.pointees:
                self.output += self.type_declarations(result, line)
                continue
            if opcode == "OpCopyObject" and operands[1] in self.chains:
                self.chains[result] = self.chains[operands[1]]
                place = self.place_type(operands[0])
                self.output.append((result, opcode, [place, operands[1]], line))
                continue
            if (opcode in _CHAINS or opcode in _MOVED_CHAINS) and self.pointer_type(
                operands[1]
            ):
                self.chain(result, opcode, operands, line)
                continue
            if opcode == "OpBitcast":
                if operands[0] in self.module.pointees:
                    opcode = "OpConvertUToPtr"
                elif self.pointer_type(operands[1]):
                    opcode = "OpConvertPtrToU"
            if opcode in {"OpName", "OpDecorate", "OpLine"} or not operands:
                self.output.append((result, opcode, operands, line))
                continue
            memory = _MEMORY_OPERANDS.get(opcode, ())
            rewritten = list(operands)
            for position, operand in enumerate(operands):
                if self.pointer_type(operand) is None:
                    continue
                if opcode == "OpPhi" and operand in self.chains:
                    raise SpirvInstructionUnsupportedError(
                        opcode, "chooses between places in device memory"
                    )
                if position in memory:
                    self.survey_alignment(self.root(operand), operands)
                    rewritten[position] = self.memory(operand, line)
                else:
                    rewritten[position] = self.address(operand, line)
            self.output.append((result, opcode, rewritten, line))
        first_type = next(
            index
            for index, (_result, opcode, _operands, _line) in enumerate(self.output)
            if opcode.startswith("OpType")
        )
        return [
            *self.output[:first_type],
            *self.header,
            *self.prelude,
            *self.output[first_type:],
        ]


def import_device_pointers(instructions):
    """``(instructions, alignments)``: the module with its addresses and its places in device memory told apart."""
    if not any(
        opcode == "OpTypePointer" and operands[:1] == [_STORAGE]
        for _result, opcode, operands, _line in instructions
    ):
        return instructions, {}
    pointers = _Import(_Module(instructions))
    return pointers.run(), pointers.alignments


def name_device_references(types, constants, constant_types):
    """Give every reference type the name of its block, and write the null addresses of the module."""
    for info in types.values():
        if info.get("kind") == "device_reference":
            info["name"] = types[info["type_id"]]["name"]
    for constant, type_id in constant_types.items():
        info = types.get(type_id, {})
        if info.get("kind") == "device_reference":
            constants[constant] = FunctionCallNode(info["name"], ["0ul"])


def device_reference_attributes(
    types, alignments, decorations, member_decorations, array_length
):
    """``{structure type: (attributes, member offsets)}`` of the blocks that addresses point at."""
    found = {}
    aligned = {}
    for pointer, info in types.items():
        if info.get("kind") == "device_reference":
            aligned.setdefault(info["type_id"], []).append(alignments.get(pointer))
    for struct_id, stated in aligned.items():
        alignment = min((n for n in stated if n), default=_DEFAULT_ALIGNMENT)
        layouts, reason = [], None
        for name in (STD430_LAYOUT, SCALAR_BLOCK_LAYOUT, STD140_LAYOUT):
            try:
                offsets = device_block_layout(
                    name,
                    struct_id,
                    types,
                    decorations,
                    member_decorations,
                    array_length,
                )
            except ValueError as error:
                reason = reason or error
                continue
            layouts.append(
                (any(n is not None for n in offsets), len(layouts), name, offsets)
            )
        if not layouts:
            raise SpirvBlockLayoutUnsupportedError(
                types[struct_id]["name"],
                f"is the target of a pointer and has a layout that is not std430, scalar or std140 ({reason})",
            )
        _moved, _order, layout, offsets = min(layouts)
        found[struct_id] = (
            [
                f"buffer_reference({alignment})",
                f"buffer_layout({layout})",
                *storage_block_memory_qualifiers(
                    decorations.get(struct_id, ()),
                    member_decorations.get(struct_id, ()),
                    len(offsets),
                ),
            ],
            offsets,
        )
    return found
