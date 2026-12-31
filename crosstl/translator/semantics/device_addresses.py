"""Buffer references as 64-bit addresses, for targets that read device memory through an address.

A value of a buffer reference type (:mod:`.buffer_references`) is the address of a block in device memory, and
``head.v`` reads the memory it points at. SPIR-V and Slang reach that memory through a pointer made from an address, so
:func:`lower_buffer_references` declares every reference as a ``uint64_t``, which takes the same 8 bytes in a buffer
(GL_EXT_buffer_reference, "Buffer reference variables"), and computes the byte address of every access from the layout
the block declares:

- a read of a scalar or vector is ``device_load_vec4(address, alignment)`` and a write
  ``device_store_vec4(address, alignment, value)``. The alignment is the largest the declarations guarantee;
- matrices, structures and arrays are read and written member by member, in generated functions;
- ``Node(address)``, ``uint64_t(node)`` and their ``uvec2`` forms are conversions, and ``node + 1`` and ``node[1]``
  step by the size of the block rounded up to its alignment (GL_EXT_buffer_reference2);
- an atomic on a member is ``device_atomicAdd_uint(address, value)``.

A block declared ``coherent`` or ``volatile`` is accessed with ``device_volatile_load_*`` and
``device_volatile_store_*``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .. import ast as A
from ..codegen.buffer_member_layout import (
    MEMBER_LAYOUT_QUALIFIERS,
    member_attribute_names,
    member_is_row_major,
)
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .buffer_references import is_buffer_reference
from .hub_types import call_name, type_from_node
from .lane_reads import parse_helper_function
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages
from .structured_layouts import _matrix_spelling, _vector_layout

__all__ = ["DEVICE_CALL", "DeviceAddressError", "lower_buffer_references"]

# The functions this pass writes and a generator with device addresses reads.
DEVICE_CALL = re.compile(
    r"device_(?P<volatile>volatile_)?(?P<verb>load|store|atomic[A-Z][A-Za-z]*)_(?P<type>\w+)"
)
_HELPER = "cgl_device_"
_ADDRESS = "uint64_t"
_VECTORS = {
    ("f", 16): ("float16", "f16vec"),
    ("f", 32): ("float", "vec"),
    ("f", 64): ("double", "dvec"),
    ("i", 8): ("int8", "i8vec"),
    ("i", 16): ("int16", "i16vec"),
    ("i", 32): ("int", "ivec"),
    ("i", 64): ("int64_t", "i64vec"),
    ("u", 8): ("uint8", "u8vec"),
    ("u", 16): ("uint16", "u16vec"),
    ("u", 32): ("uint", "uvec"),
    ("u", 64): ("uint64_t", "u64vec"),
}
_LANES = {
    name: lane for text in ("xyzw", "rgba", "stpq") for lane, name in enumerate(text)
}
_ATOMICS = frozenset(
    {
        "atomicAdd",
        "atomicAnd",
        "atomicOr",
        "atomicXor",
        "atomicMin",
        "atomicMax",
        "atomicExchange",
        "atomicCompSwap",
    }
)
_ATOMIC_TYPES = frozenset({"int", "uint", "int64_t", "uint64_t"})
_OUTPUTS = frozenset({"out", "inout"})
# The targets that read memory through a pointer, which must be aligned for its vector type.
_POINTER_TARGETS = frozenset({"metal", "cuda", "hip", "opencl"})


class _RepeatableCalls:
    """The calls in an address that only read memory or convert a value."""

    def __init__(self, references=()):
        self.references = references

    def __contains__(self, name):
        if name in self.references:
            return True
        found = DEVICE_CALL.fullmatch(name)
        if found is not None:
            return found["verb"] == "load"
        return name == "buffer_load" or name.startswith(
            (f"{_HELPER}load_", f"{_HELPER}from_words", f"{_HELPER}to_words")
        )


class DeviceAddressError(TranslationDiagnostic):
    """An access through a buffer reference that has no form with an explicit address."""

    code = f"{CODE_PREFIX}buffer-reference-access-unsupported"


@dataclass(frozen=True)
class _Layout:
    """How a value lies in memory: ``value`` (a scalar or vector), ``matrix``, ``array``, ``struct`` or ``column``.

    A ``column`` is one column of a matrix stored by rows: its lanes lie ``stride`` bytes apart.
    """

    form: str
    size: int
    alignment: int
    text: str = ""  # the CrossGL type of a value, a matrix or a structure
    kind: str = ""
    lanes: int = 1
    bits: int = 32
    element: _Layout | None = (
        None  # a lane, a stored column or row, or an array element
    )
    stride: int = 0
    count: int = 0  # columns of a matrix, elements of an array, 0 for a runtime array
    row_major: bool = False
    members: tuple = ()  # (name, layout, offset)


def _round(value, alignment):
    return -(-value // alignment) * alignment


def _value(kind, bits, lanes, rules, packed=False):
    if kind == "b":
        # A ``bool`` of MSL takes one byte.
        bits = 8 if rules == "metal" else 32
    scalar, vector = _VECTORS["u" if kind == "b" else kind, bits]
    size, alignment, _ = _vector_layout(
        bits // 8,
        lanes,
        {"scalar": "hlsl", "metal": "metal"}.get(rules, "std430"),
        packed,
    )
    one = _Layout("value", bits // 8, bits // 8, scalar, kind, 1, bits)
    if lanes == 1:
        return one
    return _Layout(
        "value", size, alignment, f"{vector}{lanes}", kind, lanes, bits, one, bits // 8
    )


class _Layouts:
    """The layouts of a program's types under GLSL's ``std430``, ``std140`` and ``scalar`` rules, and under MSL's."""

    def __init__(self, program, references):
        self.structs = {struct.name: struct for struct in program.structs}
        self.references = references
        self.constants = {
            constant.name: constant.value for constant in program.constants or []
        }
        self.cache = {}

    def array(self, element, count, rules):
        alignment = element.alignment
        if rules == "std140":
            alignment = _round(alignment, 16)
        stride = _round(element.size, alignment)
        return _Layout(
            "array",
            stride * count,
            alignment,
            element=element,
            stride=stride,
            count=count,
        )

    def matrix(self, columns, rows, bits, rules, row_major):
        text = f"{'dmat' if bits == 64 else 'mat'}{columns}x{rows}"
        vector = _value("f", bits, columns if row_major else rows, rules)
        stored = self.array(vector, rows if row_major else columns, rules)
        return _Layout(
            "matrix",
            stored.size,
            stored.alignment,
            text,
            "f",
            rows,
            bits,
            vector,
            stored.stride,
            columns,
            row_major,
        )

    def of(self, node, rules, row_major=False, packed=False):
        if isinstance(node, A.ArrayType):
            size = node.size
            while isinstance(size, A.IdentifierNode):
                size = self.constants.get(size.name)
            count = getattr(size, "value", size) or 0
            element = self.of(node.element_type, rules, row_major, packed)
            return self.array(element, int(count), rules)
        name = getattr(node, "name", None)
        if name in self.references:
            return _Layout("value", 8, 8, _ADDRESS, "u", 1, 64)
        value = type_from_node(node)
        if value is not None and (
            value.kind == "b" or (value.kind, value.bits) in _VECTORS
        ):
            return _value(value.kind, value.bits, value.lanes, rules, packed)
        matrix = _matrix_spelling(name)
        if isinstance(node, A.MatrixType):
            element = type_from_node(node.element_type)
            matrix = int(node.cols), int(node.rows), element.bits
        if matrix is not None:
            return self.matrix(*matrix, rules, row_major)
        if isinstance(self.structs.get(name), A.EnumNode):
            underlying = self.structs[name].underlying_type
            return self.of(underlying or A.PrimitiveType("int"), rules)
        if name in self.structs:
            return self.struct(name, rules)
        raise DeviceAddressError(
            f"a buffer reference block holds a value of type {node}, which has no layout"
        )

    def struct(self, name, rules):
        key = name, rules
        if key not in self.cache:
            offset, alignment, members = 0, 1, []
            for member in self.structs[name].members:
                packed = rules == "metal" and "packed" in member_attribute_names(member)
                layout = self.of(
                    member.member_type, rules, member_is_row_major(member), packed
                )
                placed = self.placement(member)
                least = max(layout.alignment, placed.get("align", 1))
                offset = _round(max(offset, placed.get("offset", 0)), least)
                members.append((member.name, layout, offset))
                offset += layout.size
                alignment = max(alignment, least)
            if rules == "std140":
                alignment = _round(alignment, 16)
            self.cache[key] = _Layout(
                "struct",
                _round(offset, alignment),
                alignment,
                name,
                members=tuple(members),
            )
        return self.cache[key]

    @staticmethod
    def placement(member):
        """The bytes a member's ``offset`` and ``align`` qualifiers name."""
        if not member_attribute_names(member) & MEMBER_LAYOUT_QUALIFIERS:
            return {}
        return {
            attribute.name.lower(): int(attribute.arguments[0].value)
            for attribute in member.attributes
            if attribute.name.lower() in MEMBER_LAYOUT_QUALIFIERS
        }


@dataclass
class _Place:
    """Memory at ``address`` (an expression) plus ``offset`` bytes, a multiple of ``alignment``."""

    block: A.StructNode
    address: object
    layout: _Layout
    alignment: int
    offset: int = 0
    lanes: tuple | None = None  # a swizzle of several lanes

    def expression(self):
        if not self.offset:
            return self.address
        return _sum(
            self.address, _address(A.LiteralNode(self.offset, A.PrimitiveType("uint")))
        )


def _address(node):
    return call(_ADDRESS, [node])


def _sum(left, right):
    return A.BinaryOpNode(left, "+", right)


class _Lowering(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target, blocks):
        super().__init__(program)
        self.target = target
        self.blocks = blocks
        self.layouts = _Layouts(program, blocks)
        self.functions = {}
        for function in _functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.helpers = {}
        # The function that a helper calls, by the helper's name: Metal and C++ want it declared first.
        self.called = {}

    def refuse(self, reason, node=None):
        error = DeviceAddressError(
            f"{reason} has no {self.target} translation", target=self.target
        )
        error.source_location = getattr(node, "source_location", None)
        raise error

    # The statements ---------------------------------------------------------------------------------------

    def _walk(self, node):
        """Rewrite the children of a statement in order, while the declarations before them are in scope."""
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.TypeNode):
                continue
            copies = self.array_copies(child) if scoped else None
            if copies is not None:
                set_child(node, field, key, copies)
                self._walk(copies)
                continue
            if isinstance(child, (A.StatementNode, A.VariableNode)) and not isinstance(
                child, A.AssignmentNode
            ):
                if isinstance(child, A.ExpressionStatementNode):
                    child.expression = self.effect(child.expression)
                else:
                    self._walk(child)
            else:
                in_statement = scoped and not (
                    isinstance(node, A.ForNode) and field == "condition"
                )
                rewrite = self.effect if in_statement else self.value
                set_child(node, field, key, rewrite(child))
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def array_copies(self, statement):
        """The assignments of the elements for one of a whole array through a reference, else ``None``."""
        node = getattr(statement, "expression", statement)
        if not isinstance(node, A.AssignmentNode) or node.operator != "=":
            return None
        count = 0
        for side in (node.target, node.value):
            place = self.place(clone(side))
            if place is not None and place.layout.form == "array":
                count = place.layout.count
        if not count or not all(
            is_pure(side, _RepeatableCalls(self.blocks))
            for side in (node.target, node.value)
        ):
            return None
        copies = []
        for index in range(count):
            target, value = (
                A.ArrayAccessNode(
                    clone(side), A.LiteralNode(index, A.PrimitiveType("int"))
                )
                for side in (node.target, node.value)
            )
            copies.append(A.ExpressionStatementNode(A.AssignmentNode(target, value)))
        return A.BlockNode(copies)

    def effect(self, node):
        """Rewrite an expression whose value is not used."""
        if isinstance(node, A.AssignmentNode):
            place = self.place(node.target)
            if place is None:
                return self.value(node)
            value = self.value(node.value)
            if node.operator != "=":
                self.check_repeatable(place, node)
                value = A.BinaryOpNode(self.load(place), node.operator[:-1], value)
            return self.store(place, value, node)
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            place = self.place(node.operand)
            if place is not None:
                self.check_repeatable(place, node)
                one = call(
                    place.layout.text, [A.LiteralNode(1, A.PrimitiveType("int"))]
                )
                stepped = A.BinaryOpNode(self.load(place), node.operator[0], one)
                return self.store(place, stepped, node)
        return self.value(node)

    def check_repeatable(self, place, node):
        if not is_pure(place.address, _RepeatableCalls()):
            self.refuse(
                "a compound assignment through a buffer reference whose address has side effects",
                node,
            )

    # Types ------------------------------------------------------------------------------------------------

    def reference(self, node):
        """The block ``node`` refers to when its value is a buffer reference, else ``None``."""
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.blocks:
                return self.blocks[name]
            return self.blocks.get(
                getattr(self.scope.functions.get(name), "name", None)
            )
        if isinstance(node, A.ArrayAccessNode):
            block = self.reference(node.array_expr)
            if block is not None:
                return block
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            return self.reference(node.left)
        if isinstance(node, A.TernaryOpNode):
            return self.reference(node.true_expr)
        if isinstance(node, A.AssignmentNode):
            return self.reference(node.target)
        held = self.scope.node_type(node) or self.held_type(node)
        return self.blocks.get(getattr(held, "name", None))

    def held_type(self, node):
        """The declared type of a member or element behind a reference that was moved, as in ``(nodes + i).value.next``.

        The scope knows no type for ``nodes + i``.
        """
        if isinstance(node, A.MemberAccessNode):
            owner = self.reference(node.object_expr) or self.scope.structs.get(
                getattr(self.held_type(node.object_expr), "name", None)
            )
            members = owner if isinstance(owner, dict) else _member_types(owner)
            return members.get(node.member)
        if isinstance(node, A.ArrayAccessNode):
            held = self.held_type(node.array_expr)
            return held.element_type if isinstance(held, A.ArrayType) else None
        return None

    def block_layout(self, block):
        """``(layout, alignment)`` of a block: a reference is a multiple of 16 bytes unless the block says otherwise."""
        rules, alignment = "std430", 16
        for attribute in block.attributes:
            arguments = attribute.arguments or []
            if attribute.name == "buffer_layout" and arguments:
                rules = str(getattr(arguments[0], "name", arguments[0]))
            elif attribute.name == "buffer_reference" and arguments:
                alignment = int(arguments[0].value)
        return self.layouts.struct(block.name, rules), alignment

    # Addresses --------------------------------------------------------------------------------------------

    def step(self, address, index, bytes_, index_type, sign="+"):
        """``address`` plus ``index`` steps of ``bytes_`` bytes; a negative index steps back."""
        if isinstance(index, A.LiteralNode) and not index.value:
            return address
        wide = _address(index)
        if index_type is None or index_type.kind != "u":
            wide = _address(call("int64_t", [index]))
        size = _address(A.LiteralNode(bytes_, A.PrimitiveType("uint")))
        return A.BinaryOpNode(address, sign, A.BinaryOpNode(wide, "*", size))

    def place(self, node):
        """The memory a member, element or swizzle reached through a reference names, else ``None``."""
        if isinstance(node, A.ArrayAccessNode):
            inner, index = node.array_expr, node.index_expr
        elif isinstance(node, A.MemberAccessNode):
            inner, index = node.object_expr, None
        elif isinstance(node, A.SwizzleNode):
            inner, index = node.vector_expr, None
        else:
            return None
        block = self.reference(inner)
        if block is not None:
            if index is not None:
                return None  # a reference to another block of an array of blocks
            layout, alignment = self.block_layout(block)
            place = _Place(block, self.value(inner), layout, alignment)
        else:
            place = self.place(inner)
            if place is None:
                return None
        if index is not None:
            return self.element(place, index, node)
        name = getattr(node, "member", None) or getattr(node, "components", None)
        return self.member(place, name, node)

    def member(self, place, name, node):
        if place.layout.form == "struct":
            for member, layout, offset in place.layout.members:
                if member == name:
                    place.layout = layout
                    place.offset += offset
                    return place
        lanes = [_LANES.get(letter, 4) for letter in str(name)]
        if place.lanes is not None:
            lanes = [place.lanes[lane] for lane in lanes]
        elif (
            place.layout.form not in ("value", "column")
            or max(lanes) >= place.layout.lanes
        ):
            self.refuse(
                f"the member {name!r} of a value behind a buffer reference", node
            )
        if len(lanes) > 1:
            place.lanes = tuple(lanes)
            return place
        place.offset += lanes[0] * place.layout.stride
        place.layout, place.lanes = place.layout.element, None
        return place

    def element(self, place, index, node):
        layout = place.layout
        if layout.element is None or place.lanes is not None:
            self.refuse("an element of this value behind a buffer reference", node)
        stride, column = layout.stride, None
        if layout.row_major:
            # A row is stored whole, so the lanes of a column lie a row apart.
            scalar = layout.element.element
            text = f"{_VECTORS[scalar.kind, scalar.bits][1]}{layout.lanes}"
            column = _Layout(
                "column",
                0,
                scalar.alignment,
                text,
                scalar.kind,
                layout.lanes,
                scalar.bits,
                scalar,
                stride,
            )
            stride = scalar.size
        if isinstance(index, A.LiteralNode) and str(index.value).isdigit():
            place.offset += int(index.value) * stride
        else:
            place.address = self.step(
                place.address, self.value(index), stride, self.scope.infer(index)
            )
            place.alignment = math.gcd(place.alignment, stride)
        place.layout = column or layout.element
        return place

    # Reads and writes -------------------------------------------------------------------------------------

    def access(self, verb, place, *rest):
        layout = place.layout
        volatile = self.is_volatile(place)
        # An access is aligned to its largest scalar at least (VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314).
        alignment = max(math.gcd(place.alignment, place.offset), layout.bits // 8)
        arguments = [
            place.expression(),
            A.LiteralNode(alignment, A.PrimitiveType("uint")),
            *rest,
        ]
        name = f"device_{'volatile_' if volatile else ''}{verb}_{layout.text}"
        node = call(name, arguments)
        if self.target in ("directx", "hlsl"):
            if volatile:
                self.refuse("a coherent or volatile buffer reference")
            if layout.bits < 32:
                self.refuse(f"a {layout.bits}-bit buffer reference access")
            node.annotations["hlsl_device_access"] = (verb, layout.text)
        if verb == "load":
            node.annotations["cgl_rule_type"] = type_from_node(A.NamedType(layout.text))
        return node

    def load(self, place):
        place = _Place(**{**vars(place), "address": clone(place.address)})
        layout = place.layout
        if layout.form != "value":
            return call(self.helper("load", place), [place.expression()])
        if self.by_lane(place):
            loaded = call(
                self.helper("load", _Place(**{**vars(place), "lanes": None})),
                [place.expression()],
            )
            if place.lanes is None:
                return loaded
            swizzle = "".join("xyzw"[lane] for lane in place.lanes)
            return A.MemberAccessNode(loaded, swizzle)
        if self.is_half(layout):
            word = _Place(**{**vars(place), "layout": _value("u", 16, 1, "scalar")})
            bits = call("uint", [self.access("load", word)])
            value = A.MemberAccessNode(call("unpackHalf2x16", [bits]), "x")
            return call(layout.text, [value])
        value = self.access("load", place)
        if layout.kind == "b":
            zero = call(layout.text, [A.LiteralNode(0, A.PrimitiveType("uint"))])
            if layout.lanes == 1:
                value = A.BinaryOpNode(value, "!=", zero)
            else:
                value = call("notEqual", [value, zero])
        if place.lanes is None:
            return value
        return A.MemberAccessNode(value, "".join("xyzw"[lane] for lane in place.lanes))

    def store(self, place, value, node):
        if any(attribute.name == "readonly" for attribute in place.block.attributes):
            self.refuse(f"a write to the readonly block '{place.block.name}'", node)
        layout = place.layout
        if layout.form == "value" and place.lanes is None:
            type_ = _VECTORS["u" if layout.kind == "b" else layout.kind, layout.bits]
            text = type_[0] if layout.lanes == 1 else f"{type_[1]}{layout.lanes}"
            if self.by_lane(place):
                return call(self.helper("store", place), [place.expression(), value])
            if self.is_half(layout):
                zero = A.LiteralNode(0.0, A.PrimitiveType("float"))
                pair = call("vec2", [call("float", [value]), zero])
                word = _Place(**{**vars(place), "layout": _value("u", 16, 1, "scalar")})
                bits = call(word.layout.text, [call("packHalf2x16", [pair])])
                return self.access("store", word, bits)
            if node is not None or layout.kind == "b":
                value = call(text, [value])
            return self.access("store", place, value)
        return call(self.helper("store", place), [place.expression(), value])

    def is_half(self, layout):
        """Whether the value is read and written as its bits, since SPIR-V output has no 16-bit float type."""
        return self.target not in ("slang", "metal") and (
            layout.kind,
            layout.bits,
        ) == ("f", 16)

    def by_lane(self, place):
        """Whether a vector is read and written lane by lane."""
        layout = place.layout
        if layout.form != "value" or layout.lanes == 1:
            return False
        if self.is_half(layout):
            return True
        if self.target not in _POINTER_TARGETS:
            return False
        # A vector of three lanes takes the place of four in Metal and OpenCL C, so its store writes the next bytes.
        return (
            layout.lanes == 3
            or self.is_volatile(place)
            or math.gcd(place.alignment, place.offset) % layout.size != 0
        )

    @staticmethod
    def is_volatile(place):
        return any(
            attribute.name in ("coherent", "volatile")
            for attribute in place.block.attributes
        )

    def helper(self, verb, place):
        """The function that reads or writes a matrix, a structure or a swizzle at an address."""
        layout = place.layout
        alignment = math.gcd(place.alignment, place.offset)
        suffix = (
            "" if place.lanes is None else "_" + "".join("xyzw"[n] for n in place.lanes)
        )
        if layout.form == "array":
            self.refuse("an array read or written whole through a buffer reference")
        name = f"{_HELPER}{verb}_{place.block.name}_{layout.text}{suffix}_{alignment}"
        if layout.row_major:
            name += "_rows"
        elif layout.form == "column":
            name += f"_every_{layout.stride}"
        if name in self.helpers:
            return name
        self.helpers[name] = (
            None  # a structure that holds itself behind a reference ends here
        )
        text = layout.text
        if place.lanes is not None:
            vector = _VECTORS["u" if layout.kind == "b" else layout.kind, layout.bits][
                1
            ]
            text = f"{'bvec' if layout.kind == 'b' else vector}{len(place.lanes)}"
        if verb == "load":
            source = (
                f"{text} {name}(uint64_t address) {{ {text} value; return value; }}"
            )
        else:
            source = f"void {name}(uint64_t address, {text} value) {{ }}"
        function = parse_helper_function(source)
        base = _Place(place.block, A.IdentifierNode("address"), layout, alignment)
        statements = []
        self.copy(verb, base, A.IdentifierNode("value"), statements, place.lanes)
        body = function.body.statements
        body[:] = [*body[:1], *statements, *body[1:]] if verb == "load" else statements
        self.helpers[name] = function
        return name

    def copy(self, verb, place, value, statements, lanes=None):
        """Append the reads or writes that copy ``value`` from or to ``place``, a scalar, vector or row at a time."""
        layout = place.layout

        def part(layout, offset, value):
            moved = _Place(
                place.block,
                place.address,
                layout,
                place.alignment,
                place.offset + offset,
            )
            self.copy(verb, moved, value, statements)

        def indexed(value, index):
            return A.ArrayAccessNode(
                clone(value), A.LiteralNode(index, A.PrimitiveType("int"))
            )

        if lanes is not None:
            for index, lane in enumerate(lanes):
                part(layout.element, lane * layout.stride, indexed(value, index))
        elif layout.form == "column":
            for lane in range(layout.lanes):
                part(layout.element, lane * layout.stride, indexed(value, lane))
        elif layout.form == "struct":
            for name, member, offset in layout.members:
                part(member, offset, A.MemberAccessNode(clone(value), name))
        elif layout.form == "array":
            if not layout.count:
                self.refuse("a structure with a runtime array read or written whole")
            for index in range(layout.count):
                part(layout.element, index * layout.stride, indexed(value, index))
        elif layout.form == "matrix" and layout.row_major:
            for column in range(layout.count):
                for row in range(layout.lanes):
                    offset = row * layout.stride + column * layout.element.stride
                    part(
                        layout.element.element,
                        offset,
                        indexed(indexed(value, column), row),
                    )
        elif layout.form == "matrix":
            for column in range(layout.count):
                part(layout.element, column * layout.stride, indexed(value, column))
        elif self.by_lane(place):
            for lane in range(layout.lanes):
                part(layout.element, lane * layout.stride, indexed(value, lane))
        elif verb == "load":
            place.address = clone(place.address)
            assignment = A.AssignmentNode(value, self.load(place))
            statements.append(A.ExpressionStatementNode(assignment))
        else:
            place.address = clone(place.address)
            statements.append(A.ExpressionStatementNode(self.store(place, value, None)))

    # Expressions ------------------------------------------------------------------------------------------

    def value(self, node):
        """Rewrite an expression whose value is used."""
        if not isinstance(node, A.ASTNode) or isinstance(node, A.TypeNode):
            return node
        if isinstance(node, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)):
            place = self.place(node)
            if place is not None:
                return self.load(place)
        stepped = self.stepped_reference(node)
        if stepped is not None:
            return stepped
        written = None
        if isinstance(node, A.AssignmentNode):
            written = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            written = node.operand
        if written is not None and self.place(clone(written)) is not None:
            return self.written_value(node, written)
        if isinstance(node, A.FunctionCallNode):
            return self.call(node)
        for field, key in child_slot_list(node):
            set_child(node, field, key, self.value(get_child(node, field, key)))
        return node

    def written_value(self, node, target):
        """An assignment, an increment or a decrement through a reference whose value is used, as a call."""
        place = self.place(target)
        if place.layout.form != "value" or place.lanes is not None:
            self.refuse("the value of an assignment through a buffer reference", node)
        value, name = None, "assigned"
        if isinstance(node, A.AssignmentNode):
            value = self.value(node.value)
            operator = node.operator[:-1]
        else:
            operator = node.operator[0]
            value = call(place.layout.text, [A.LiteralNode(1, A.PrimitiveType("int"))])
            name = "stepped" if node.is_postfix else name
        if operator:
            self.check_repeatable(place, node)
            value = A.BinaryOpNode(self.load(place), operator, value)
        arguments = [value]
        if name == "stepped":
            arguments.append(self.load(place))
        text = place.layout.text
        alignment = math.gcd(place.alignment, place.offset)
        name = f"{_HELPER}{name}_{place.block.name}_{text}_{alignment}"
        if name not in self.helpers:
            old = f", {text} old" if len(arguments) == 2 else ""
            result = "old" if old else "value"
            function = parse_helper_function(
                f"{text} {name}(uint64_t address, {text} value{old}) {{ return {result}; }}"
            )
            base = _Place(
                place.block, A.IdentifierNode("address"), place.layout, alignment
            )
            stored = self.store(base, A.IdentifierNode("value"), node)
            function.body.statements.insert(0, A.ExpressionStatementNode(stored))
            self.helpers[name] = function
        return call(name, [place.expression(), *arguments])

    def stepped_reference(self, node):
        """``reference + n``, ``reference - n`` and ``reference[n]`` as an address, or ``None``."""
        if isinstance(node, A.ArrayAccessNode):
            base, index, sign = node.array_expr, node.index_expr, "+"
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            base, index, sign = node.left, node.right, node.operator
        else:
            return None
        block = self.reference(base)
        if block is None or self.reference(index) is not None:
            return None
        layout, alignment = self.block_layout(block)
        stride = _round(layout.size, max(alignment, layout.alignment))
        index_type = self.scope.infer(index)
        return self.step(self.value(base), self.value(index), stride, index_type, sign)

    def call(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        if name == "atomicCompareExchange" and len(arguments) == 3:
            name = "atomicCompSwap"  # .atomic_forms renames the others later
        if name == "atomicLoad" and len(arguments) == 1:
            if self.place(clone(arguments[0])) is not None:
                name = "atomicOr"
                arguments.append(A.LiteralNode(0, A.PrimitiveType("int")))
        elif name == "atomicStore" and len(arguments) == 2:
            if self.place(clone(arguments[0])) is not None:
                name = "atomicExchange"
        if name in _ATOMICS and arguments:
            place = self.place(arguments[0])
            if place is not None:
                return self.atomic(name, place, arguments[1:], node)
        written = self.written_positions(name, len(arguments))
        places = {
            position: self.place(arguments[position])
            for position in written
            if self.place(clone(arguments[position])) is not None
        }
        if places:
            return self.copied_call(node, name, arguments, places)
        referred = len(arguments) == 1 and self.reference(arguments[0]) is not None
        operand = self.scope.infer(arguments[0]) if arguments and not referred else None
        if arguments:
            node.arguments[:] = [self.value(argument) for argument in arguments]
        if name in self.blocks:
            if operand is not None and operand.lanes == 2:
                return call(self.word_helper("from"), node.arguments)
            return node.arguments[0] if referred else _address(node.arguments[0])
        if referred and name in ("uvec2", "uint2"):
            return call(self.word_helper("to"), node.arguments)
        return node

    def copied_call(self, node, name, arguments, places):
        """A call that passes memory behind a reference to ``out`` and ``inout`` parameters.

        A function of its own reads the memory, makes the call with a variable and writes the variable back.
        """
        functions = [
            function
            for function in self.functions.get(name, ())
            if len(function.parameters) == len(arguments)
        ]
        if len(functions) != 1:
            self.refuse(
                "memory behind a buffer reference passed to an 'out' or 'inout' parameter of an overloaded function",
                node,
            )
        called = functions[0]
        helper = parse_helper_function("void unnamed() { }")
        helper.return_type = clone(called.return_type)
        body, after, passed = [], [], []
        suffix = ""
        for position, parameter in enumerate(called.parameters):
            own = clone(parameter)
            own.name = f"cgl_{position}"
            passed.append(A.IdentifierNode(own.name))
            place = places.get(position)
            if place is None:
                helper.parameters.append(own)
                arguments[position] = self.value(arguments[position])
                continue
            alignment = math.gcd(place.alignment, place.offset)
            suffix += f"_{position}_{place.block.name}_{alignment}"
            if place.layout.form == "column" or place.layout.row_major:
                suffix += f"_every_{place.layout.stride}"
            if place.lanes is not None:
                suffix += "_" + "".join("xyzw"[lane] for lane in place.lanes)
            arguments[position] = place.expression()
            address = A.IdentifierNode(f"{own.name}_address")
            own.qualifiers = []
            own.param_type = A.NamedType(_ADDRESS)
            own.name = address.name
            helper.parameters.append(own)
            base = _Place(place.block, address, place.layout, alignment, 0, place.lanes)
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            body.append(
                A.VariableNode(
                    passed[-1].name,
                    clone(parameter.param_type),
                    initial_value=None if "out" in qualifiers else self.load(base),
                )
            )
            after.append(
                A.ExpressionStatementNode(self.store(base, clone(passed[-1]), node))
            )
        helper.name = f"{_HELPER}copied_{name}{suffix}"
        made = call(name, passed)
        if getattr(called.return_type, "name", None) == "void":
            body += [A.ExpressionStatementNode(made), *after]
        else:
            result = A.VariableNode(
                "cgl_result", clone(called.return_type), initial_value=made
            )
            body += [result, *after, A.ReturnNode(A.IdentifierNode("cgl_result"))]
        helper.body.statements[:] = body
        self.helpers.setdefault(helper.name, helper)
        self.called[helper.name] = called
        return call(helper.name, arguments)

    def word_helper(self, direction):
        """The function that makes an address from two words, or two words from an address."""
        name = f"{_HELPER}{direction}_words"
        if direction == "from":
            source = f"uint64_t {name}(uvec2 words) {{ return uint64_t(words.x) | (uint64_t(words.y) << 32); }}"
        else:
            source = f"uvec2 {name}(uint64_t address) {{ return uvec2(uint(address), uint(address >> 32)); }}"
        self.helpers.setdefault(name, parse_helper_function(source))
        return name

    def atomic(self, name, place, operands, node):
        type_ = place.layout.text
        if type_ not in _ATOMIC_TYPES or place.lanes is not None:
            self.refuse(
                f"{name} on a {type_ or place.layout.form} behind a buffer reference",
                node,
            )
        hlsl = self.target in ("directx", "hlsl")
        if hlsl:
            if self.is_volatile(place):
                self.refuse("a coherent or volatile buffer reference", node)
            if len(operands) != (2 if name == "atomicCompSwap" else 1):
                self.refuse(
                    f"{name} with explicit memory operands through a buffer reference",
                    node,
                )
        values = [call(type_, [self.value(operand)]) for operand in operands]
        result = call(f"device_{name}_{type_}", [place.expression(), *values])
        if hlsl:
            result.annotations["hlsl_device_access"] = (name, type_)
        result.annotations["cgl_rule_type"] = type_from_node(A.NamedType(type_))
        return result

    def written_positions(self, name, count):
        return {
            position
            for function in self.functions.get(name, ())
            if len(function.parameters) == count
            for position, parameter in enumerate(function.parameters)
            if _OUTPUTS & {str(q).lower() for q in parameter.qualifiers or []}
        }


def _member_types(struct):
    return {
        member.name: getattr(member, "member_type", None)
        for member in getattr(struct, "members", None) or []
    }


def _functions(program):
    for node in program.walk():
        if isinstance(node, A.FunctionNode):
            yield node


def _declare_addresses(root, names):
    """Declare every value of a type in ``names`` as a 64-bit address, once per shared type node."""
    seen = set()
    for node in root.walk():
        if (
            isinstance(node, A.NamedType)
            and node.name in names
            and id(node) not in seen
        ):
            seen.add(id(node))
            node.name = _ADDRESS


def _place_helpers(program, lowering):
    """Declare each helper before the functions of ``program``, or after the one it calls."""
    lists = [program.functions]
    lists += [stage.local_functions for stage in program_stages(program)]
    for name, called in lowering.called.items():
        helper = lowering.helpers.pop(name)
        for functions in lists:
            for index, function in enumerate(functions or []):
                if function is called:
                    functions.insert(index + 1, helper)
                    break
            else:
                continue
            break
        else:
            lowering.helpers[name] = helper
    program.functions = [*lowering.helpers.values(), *program.functions]


def lower_buffer_references(program, target) -> int:
    """Replace the buffer references of ``program`` by addresses; returns how many blocks there were."""
    blocks = {s.name: s for s in program.structs if is_buffer_reference(s)}
    if not blocks:
        return 0
    lowering = _Lowering(program, target, blocks)
    lowering.run_program()
    program.structs = [s for s in program.structs if s.name not in blocks]
    _place_helpers(program, lowering)
    _declare_addresses(program, set(blocks))
    return len(blocks)
