"""Buffers that another language lays out differently, as HLSL structured buffers of explicitly padded structures.

An HLSL structured buffer packs its elements: every scalar is aligned to its own size and a vector to its scalar
(D3D11.3 functional specification, section 5.3.7). MSL and std430 align vectors, and the structures that hold them, to
more than that (see :mod:`.structured_layouts`), so their elements have gaps that HLSL leaves out. Declaring those gaps
as members gives an HLSL element the offsets and the stride of its source::

    struct Particle { float mass; float3 position; };         // MSL: position at byte 16, 32 bytes per element

    struct Particle_layout {
        float mass;
        uint padding0[3];
        float3 position;
        uint padding1;
    };

:func:`pad_structured_layouts` gives each marked buffer such an element type. A member of an element keeps its type and
stays an l-value, so reads, writes, updates, atomics and ``out`` arguments need no change, and 16-bit and 64-bit members
keep their native loads. The rest of the program keeps using the source's own structure:

* a three-component vector as the element of a buffer or an array is held in
  ``struct vec3_stride16 { float3 value; uint padding0; }``, and ``points[i]`` becomes ``points[i].value``;
* a padded structure read as a value goes through a generated function that copies its members;
* a store of a whole structure becomes one store per member, which leaves the padding as it was.

A Direct3D structured buffer holds elements of up to 2,048 bytes, so a larger element keeps its mark as well.

A layout that padding cannot express (columns of a matrix that lie apart, MSL's one-byte booleans, 8-bit values, which
HLSL has no type for) keeps its mark, and :mod:`.structured_layouts` stores the buffer as 32-bit words or refuses it.
Append and consume buffers are left to that pass too. The marks of the padded buffers are removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import ast as A
from .builtin_definitions import define_builtin_functions
from .hub_types import call_name, iter_functions
from .member_placements import refuse_unplaced_storage_member_offsets
from .narrow_storage import split_refused_elements
from .rewrite import call, child_slots, get_child, is_pure, set_child
from .structured_layout_arguments import ElementArgumentCopies
from .structured_layouts import (
    _QUEUES,
    _SOURCE_RULES,
    _STATEMENT_SLOTS,
    HLSL_TARGETS,
    StructuredLayoutUnsupportedError,
    _buffer_type,
    _canonicalize_buffer_calls,
    _is_buffer_array,
    _layout,
    _parse_helpers,
    _rename_hiding_locals,
    _round,
    _same_layout,
    _Shape,
    _Shapes,
    _substitute,
    exceeds_direct3d_element,
    legalize_structured_layouts,
)

__all__ = ["PLACED_MEMBERS", "legalize_buffer_layouts", "pad_structured_layouts"]

# The annotation of the generated structures: HLSL places what they hold where the source does.
PLACED_MEMBERS = "placed_members"

# The attributes a padded member keeps. HLSL packs every vector, and the others are interface semantics.
_STORAGE_ATTRIBUTES = frozenset({"row_major", "column_major"})


def legalize_buffer_layouts(program, target, source="") -> int:
    """Give every buffer with a declared layout a form of ``target`` with that layout; returns how many changed."""
    changed = pad_structured_layouts(program, target)
    split = split_refused_elements(program, source, target)
    if split:
        # A double read from two words is joined by a function that some targets lack.
        define_builtin_functions(program, target, source)
    return changed + split + legalize_structured_layouts(program, target)


@dataclass
class _Storage:
    """How a buffer holds a value of ``shape``.

    ``type`` is its declared type. ``members`` maps the members of a padded structure to their storage, ``element`` is
    the storage of an array's elements, and ``held`` tells that the value is the ``value`` member of ``type``. With
    none of them the value is stored as the type the program uses.
    """

    shape: _Shape
    type: object
    members: dict = field(default_factory=dict)
    element: _Storage | None = None
    held: bool = False
    # The value a ``held`` storage contains.
    value: _Storage | None = None
    # What HLSL aligns ``type`` to, where that is a padded structure.
    alignment: int = 1

    @property
    def plain(self):
        return not (self.members or self.element or self.held)


def _stem(shape):
    """The start of the name of a structure that holds a value of ``shape``."""
    if shape.form == "array":
        return f"{_stem(shape.element)}_{shape.count}"
    if shape.form == "opaque":
        kind, bits, rows, columns = shape.opaque
        return f"{kind}{bits}" + (f"mat{columns}x{rows}" if columns else f"vec{rows}")
    return shape.key()


def _padding_alignment(members):
    """The alignment of the widest padding member."""
    types = [
        getattr(member.member_type, "element_type", member.member_type)
        for member in members
        if member.name.startswith("padding")
    ]
    return max((4 if item.name == "uint" else 2 for item in types), default=1)


class _Inexpressible(Exception):
    """Padding cannot give the element its layout."""


class _Structures:
    """The padded structures of a program."""

    def __init__(self, program, source):
        self.source = source
        self.shapes = _Shapes(program, source)
        self.originals = {struct.name: struct for struct in program.structs or []}
        self.declared = []
        self.cache = {}
        self.kept = set()  # the keys of the cache that planned buffers use

    def name(self, stem):
        name, index = stem, 1
        while name in self.originals or name in self.shapes.structs:
            index += 1
            name = f"{stem}{index}"
        self.originals[name] = None
        return name

    def element(self, type_node, context):
        """The storage of a buffer element of ``type_node``, or ``None`` when HLSL gives it its layout already."""
        shape = self.shapes.of(type_node, context)
        if exceeds_direct3d_element(shape.stride):
            raise _Inexpressible
        if _same_layout(shape, "hlsl"):
            return None
        return self.repeated(shape, type_node)

    def repeated(self, shape, type_node):
        """The storage of ``shape`` as an element of a buffer or an array."""
        size, alignment, _leaves = _layout(shape, self.source)
        stride = _round(size, alignment)
        storage = self.single(shape, type_node)
        size, alignment = self.native(storage)
        if _round(size, alignment) == stride:
            return storage
        key = (str(storage.type), stride)
        if key not in self.cache:
            stem = _stem(shape)
            members = [A.StructMemberNode("value", storage.type)]
            self.pad(members, size, stride, alignment)
            alignment = max(alignment, _padding_alignment(members))
            struct = A.StructNode(self.name(f"{stem}_stride{stride}"), members)
            self.declared.append(struct)
            self.cache[key] = struct.name, alignment
        name, alignment = self.cache[key]
        return _Storage(
            shape, A.NamedType(name), held=True, value=storage, alignment=alignment
        )

    def single(self, shape, type_node):
        """The storage of one value of ``shape``, whose offsets are the source's and whose size may be smaller."""
        source, native = _layout(shape, self.source), _layout(shape, "hlsl")
        if self.holds_narrow(shape):
            raise _Inexpressible
        if source[2] == native[2] and self.same_end(shape):
            return _Storage(shape, type_node)
        if shape.form == "array":
            element = self.repeated(shape.element, type_node.element_type)
            if element.plain:
                raise _Inexpressible
            return _Storage(
                shape, A.ArrayType(element.type, type_node.size), element=element
            )
        if shape.form != "struct":
            raise _Inexpressible
        if shape.name not in self.cache:
            self.cache[shape.name] = self.structure(shape)
        return self.cache[shape.name]

    def same_end(self, shape):
        """Whether a structure or an array ends where the source ends it, even if no value follows there.

        DXC ends both on their std430 alignment when it compiles for Vulkan without ``-fvk-use-dx-layout``. With its
        padding declared inside, a value has one size under both rules.
        """
        if shape.form == "array":
            shape = shape.element
        elif shape.form != "struct":
            return True
        source, native = _layout(shape, self.source), _layout(shape, "hlsl")
        return _round(*source[:2]) == _round(*native[:2])

    @staticmethod
    def holds_narrow(shape):
        """Whether ``shape`` holds a one-byte value, which HLSL stores in 32 bits."""
        if shape.form == "array":
            return _Structures.holds_narrow(shape.element)
        if shape.form == "opaque":
            return shape.opaque[1] == 8 or shape.opaque[0] == "b"
        return (
            any(
                _Structures.holds_narrow(member)
                for _name, member, _word in shape.members
            )
            and shape.form == "struct"
        )

    def native(self, storage):
        """``(size, alignment)`` HLSL gives ``storage``, padding included."""
        if storage.plain:
            return _layout(storage.shape, "hlsl")[:2]
        size, alignment, _leaves = _layout(storage.shape, self.source)
        if storage.element is not None:
            return size, self.native(storage.element)[1]
        return _round(size, alignment), storage.alignment

    def structure(self, shape):
        original = self.originals.get(shape.name)
        if original is None:
            raise _Inexpressible  # a structure of one stage, or one of the generated ones
        names = {member.name for member in original.members}
        members, storages = [], {}
        offset, source_offset = 0, 0
        for member, (name, member_shape, _word) in zip(original.members, shape.members):
            size, alignment, _leaves = _layout(member_shape, self.source)
            source_offset = _round(source_offset, alignment)
            storage = self.single(member_shape, member.member_type)
            native_size, native_alignment = self.native(storage)
            offset = self.pad(members, offset, source_offset, native_alignment, names)
            attributes = [
                attribute
                for attribute in member.attributes
                if str(getattr(attribute, "name", "")).lower() in _STORAGE_ATTRIBUTES
            ]
            members.append(
                A.StructMemberNode(name, storage.type, attributes=attributes)
            )
            storages[name] = storage
            offset += native_size
            source_offset += size
        struct = A.StructNode(self.name(f"{shape.name}_layout"), members)
        size, alignment, _leaves = _layout(shape, self.source)
        widest = max(self.native(item)[1] for item in storages.values())
        self.pad(members, offset, _round(size, alignment), widest, names)
        self.declared.append(struct)
        return _Storage(
            shape,
            A.NamedType(struct.name),
            members=storages,
            alignment=max(widest, _padding_alignment(members)),
        )

    @staticmethod
    def pad(members, offset, end, alignment, names=()):
        """Append the members that fill the bytes from ``offset`` to ``end``; returns ``end``.

        ``alignment`` is what HLSL aligns the next value, or the end of the structure, to: a gap that it leaves by
        itself is not filled.
        """
        if offset > end:
            raise _Inexpressible
        if _round(offset, alignment) == end:
            return end
        count = sum(1 for member in members if member.name.startswith("padding"))
        for width, type_name in ((2, "uint16"), (4, "uint")):
            gap = end - offset
            words = 1 if width == 2 and offset % 4 == 2 and gap >= 2 else gap // 4
            if width == 2 and offset % 4 == 0 or not words:
                continue
            while f"padding{count}" in names:
                count += 1
            type_node = A.PrimitiveType(type_name)
            if words > 1:
                type_node = A.ArrayType(type_node, words)
            members.append(A.StructMemberNode(f"padding{count}", type_node))
            count += 1
            offset += width * words
        if offset != end:
            raise _Inexpressible
        return end


@dataclass
class _Buffer:
    name: str
    storage: _Storage
    readonly: bool
    array: bool


@dataclass
class _Place:
    """An access to a padded buffer: the expression that names it and its storage."""

    node: object
    storage: _Storage
    readonly: bool = False

    @property
    def shape(self):
        return self.storage.shape


def _member(node, name):
    return A.MemberAccessNode(node, name)


class _Rewriter:
    def __init__(self, program, target, parameter_plans):
        self.program = program
        self.target = target
        self.buffers = {}
        self.parameter_plans = parameter_plans
        self.helpers = {}
        self.element_arguments = ElementArgumentCopies(
            program, self.padded_access, self.value_type, self.refuse
        )

    def refuse(self, reason):
        raise StructuredLayoutUnsupportedError(reason, target=self.target)

    @staticmethod
    def value_type(shape):
        return A.NamedType(shape.name)

    # Accesses --------------------------------------------------------------------------

    def storage_of(self, node):
        """The :class:`_Buffer` and :class:`_Storage` that ``node`` names, or ``None``; ``node`` is not changed."""
        if isinstance(node, A.ArrayAccessNode):
            buffer = self.buffer(node.array_expr)
            if buffer is not None:
                return buffer, buffer.storage
        for name in ("object_expr", "vector_expr", "array_expr"):
            if hasattr(node, name):
                found = self.storage_of(getattr(node, name))
                break
        else:
            return None
        if found is None:
            return None
        buffer, storage = found
        while storage.held:
            storage = storage.value
        if storage.plain:
            return buffer, storage
        if storage.element is not None and isinstance(node, A.ArrayAccessNode):
            return buffer, storage.element
        if storage.members and isinstance(node, A.MemberAccessNode):
            if node.member in storage.members:
                return buffer, storage.members[node.member]
        self.refuse(f"an access to {buffer.name} that its layout cannot follow")

    def padded_access(self, node):
        """The place of a value whose storage is another type than the program's, or ``None``."""
        found = self.storage_of(node)
        if found is None:
            return None
        buffer, storage = found
        while storage.held:
            storage = storage.value
        return None if storage.plain else _Place(node, storage, buffer.readonly)

    def buffer(self, node):
        """The buffer that ``node`` names whole."""
        if isinstance(node, A.IdentifierNode):
            buffer = self.buffers.get(node.name)
            return buffer if buffer is not None and not buffer.array else None
        if isinstance(node, A.ArrayAccessNode) and isinstance(
            node.array_expr, A.IdentifierNode
        ):
            buffer = self.buffers.get(node.array_expr.name)
            return buffer if buffer is not None and buffer.array else None
        return None

    def place(self, node):
        """Rewrite an access inside a padded buffer: its :class:`_Place`, or ``None`` for any other expression."""
        found = self.storage_of(node)
        if found is None:
            return None
        buffer, storage = found
        self.rewrite_chain(node)
        while storage.held:
            node, storage = _member(node, "value"), storage.value
        return _Place(node, storage, buffer.readonly)

    def rewrite_chain(self, node):
        """Rewrite the indices of the access ``node`` and select the held values below it."""
        if isinstance(node, A.ArrayAccessNode):
            buffer = self.buffer(node.array_expr)
            if buffer is not None:
                if isinstance(node.array_expr, A.ArrayAccessNode):
                    selector = node.array_expr
                    selector.index_expr = self.expression(selector.index_expr)
                node.index_expr = self.expression(node.index_expr)
                return
        slot = next(
            name
            for name in ("object_expr", "vector_expr", "array_expr")
            if hasattr(node, name)
        )
        inner = self.place(getattr(node, slot))
        set_child(node, slot, None, inner.node)
        if isinstance(node, A.ArrayAccessNode):
            node.index_expr = self.expression(node.index_expr)

    # Reads and writes ------------------------------------------------------------------

    def read(self, place):
        if place.storage.plain:
            return place.node
        if place.shape.form != "struct":
            self.refuse(
                "an array of a structured-buffer element cannot be read as a value"
            )
        return call(self.load_helper(place.storage), [place.node])

    def load_helper(self, storage):
        name = f"__cgl_load_{storage.type.name}"
        if name not in self.helpers:
            lines = [
                f"{target} = {source};"
                for target, source in self.copies(storage, "value", "stored", load=True)
            ]
            self.helpers[name] = (
                f"{storage.shape.name} {name}({storage.type.name} stored) "
                f"{{ {storage.shape.name} value; {' '.join(lines)} return value; }}"
            )
        return name

    def copies(self, storage, value, stored, load):
        """The ``(target, source)`` texts that copy ``value`` from (``load``) or to ``stored``."""
        if storage.held:
            yield from self.copies(storage.value, value, f"{stored}.value", load)
        elif storage.plain:
            for place in self.plain_places(storage.shape):
                source, target = f"{stored}{place}", f"{value}{place}"
                yield (target, source) if load else (source, target)
        elif storage.members:
            for name, member in storage.members.items():
                yield from self.copies(
                    member, f"{value}.{name}", f"{stored}.{name}", load
                )
        else:
            for index in range(storage.shape.count):
                yield from self.copies(
                    storage.element, f"{value}[{index}]", f"{stored}[{index}]", load
                )

    def plain_places(self, shape):
        """The parts that a value of ``shape`` is copied in: HLSL converts the elements of half arrays singly."""
        if shape.form != "array" or not self.holds_half(shape):
            yield ""
            return
        for index in range(shape.count):
            for place in self.plain_places(shape.element):
                yield f"[{index}]{place}"

    @staticmethod
    def holds_half(shape):
        if shape.form == "array":
            return _Rewriter.holds_half(shape.element)
        if shape.form == "opaque":
            return shape.opaque[1] == 16
        return any(
            _Rewriter.holds_half(member) for _name, member, _word in shape.members or ()
        )

    def write(self, place, value):
        """The block that stores the padded structure ``value`` one member at a time."""
        if place.shape.form != "struct":
            self.refuse(
                "an array of a structured-buffer element cannot be written as a value"
            )
        statements = []
        self.fix_indices(place.node, statements)
        if not isinstance(value, A.IdentifierNode):
            local = "__cgl_value"
            statements.append(
                A.VariableNode(local, A.NamedType(place.shape.name), value)
            )
            value = A.IdentifierNode(local)
        texts = [
            f"{target} = {source};"
            for target, source in self.copies(
                place.storage, "__cgl_source", "__cgl_target", load=False
            )
        ]
        function = _parse_helpers([f"void __cgl_store() {{ {' '.join(texts)} }}"])[0]
        _substitute(function.body, {"__cgl_source": value, "__cgl_target": place.node})
        return A.BlockNode([*statements, *function.body.statements])

    @staticmethod
    def fix_indices(node, statements):
        """Move every index of ``node`` that a store or a second evaluation may change into a local."""
        steps = []
        while not isinstance(node, A.IdentifierNode):
            if isinstance(node, A.ArrayAccessNode):
                steps.append(node)
            node = next(
                getattr(node, name)
                for name in ("object_expr", "vector_expr", "array_expr")
                if hasattr(node, name)
            )
        for step in reversed(steps):
            if _is_fixed(step.index_expr):
                continue
            name = f"__cgl_index{len(statements)}"
            statements.append(
                A.VariableNode(
                    name, A.PrimitiveType("uint"), call("uint", [step.index_expr])
                )
            )
            step.index_expr = A.IdentifierNode(name)

    # Traversal -------------------------------------------------------------------------

    def expression(self, node):
        """Rewrite ``node`` read as a value; returns its replacement."""
        if isinstance(node, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)):
            place = self.place(node)
            if place is not None:
                return self.read(place)
        if isinstance(node, A.AssignmentNode):
            replacement = self.assignment(node)
            if isinstance(replacement, A.BlockNode):
                self.refuse(
                    "an assignment of a whole structured-buffer element used as a value is not supported"
                )
            return replacement
        if isinstance(node, A.FunctionCallNode):
            return self.function_call(node)
        if isinstance(node, A.IdentifierNode) and node.name in self.buffers:
            self.refuse_escape(self.buffers[node.name])
        for slot, key in list(child_slots(node)):
            child = get_child(node, slot, key)
            if isinstance(child, A.ASTNode):
                if isinstance(child, (A.StatementNode, A.VariableNode)):
                    self.statement(child)
                else:
                    set_child(node, slot, key, self.expression(child))
        return node

    def assignment(self, node):
        place = self.place(node.target)
        node.value = self.expression(node.value)
        if place is None:
            node.target = self.expression(node.target)
            return node
        if place.readonly:
            self.refuse("a store to a read-only structured buffer")
        if place.storage.plain:
            node.target = place.node
            return node
        if node.operator != "=":
            self.refuse("a compound assignment to a whole structure")
        return self.write(place, node.value)

    def buffer_argument(self, name, index, argument):
        """Whether ``argument`` passes a padded buffer, or a pointer into one, to parameter ``index`` of ``name``.

        A function of the program must declare the same layout; the built-in buffer functions take any.
        """
        offset = None
        if isinstance(argument, A.BinaryOpNode) and argument.operator in ("+", "-"):
            argument, offset = argument.left, argument
        root = argument
        if isinstance(root, A.ArrayAccessNode) and self.buffer(root) is not None:
            root.index_expr = self.expression(root.index_expr)
            root = root.array_expr
        buffer = (
            self.buffers.get(root.name) if isinstance(root, A.IdentifierNode) else None
        )
        if buffer is None:
            return False
        plans = [
            parameters[index] if index < len(parameters) else None
            for parameters in self.parameter_plans.get(name, [])
        ]
        if not plans and not name.startswith("buffer_"):
            self.refuse_escape(buffer)
        for plan in plans:
            if plan is None or plan.storage.shape != buffer.storage.shape:
                self.refuse(
                    f"the structured buffer {buffer.name} is passed to {name}, whose parameter does not take its "
                    "layout"
                )
            if buffer.readonly and not plan.readonly:
                self.refuse(
                    f"the read-only structured buffer {buffer.name} is passed to a writable parameter of {name}"
                )
        if offset is not None:
            offset.right = self.expression(offset.right)
        return True

    def refuse_escape(self, buffer):
        self.refuse(
            f"the structured buffer {buffer.name} is used other than through an element"
        )

    def function_call(self, node):
        callee = node.function
        if isinstance(callee, A.MemberAccessNode):
            # A method of a buffer or of an array of buffers, such as GetDimensions, is not an access to an element.
            owner = callee.object_expr
            if self.buffer(owner) is not None:
                if isinstance(owner, A.ArrayAccessNode):
                    owner.index_expr = self.expression(owner.index_expr)
            elif getattr(owner, "name", None) not in self.buffers:
                callee.object_expr = self.expression(owner)
        name = call_name(node)
        for index, argument in enumerate(node.arguments or []):
            if not self.buffer_argument(name, index, argument):
                node.arguments[index] = self.expression(argument)
        return node

    def statement(self, node):
        if not isinstance(node, A.ASTNode):
            return
        for slot, key in list(child_slots(node)):
            child = get_child(node, slot, key)
            if isinstance(child, A.AssignmentNode):
                replacement = self.assignment(child)
            elif isinstance(child, A.ExpressionStatementNode) and isinstance(
                child.expression, A.AssignmentNode
            ):
                replacement = self.assignment(child.expression)
                if not isinstance(replacement, A.BlockNode):
                    child.expression = replacement
                    continue
            elif isinstance(child, (A.StatementNode, A.VariableNode)):
                self.statement(child)
                continue
            elif isinstance(child, A.ASTNode):
                replacement = self.expression(child)
            else:
                continue
            if isinstance(replacement, A.BlockNode) and not (
                isinstance(node, A.BlockNode) or slot in _STATEMENT_SLOTS
            ):
                self.refuse(
                    "a store of a whole structured-buffer element in a loop header or other expression position is "
                    "not supported"
                )
            set_child(node, slot, key, replacement)


def _is_fixed(node):
    """Whether ``node`` has one value while a buffer is written: it reads no memory and changes nothing."""
    if isinstance(node, (A.ArrayAccessNode, A.FunctionCallNode)):
        if isinstance(node, A.ArrayAccessNode) or len(node.arguments or []) != 1:
            return False
    return is_pure(node) and all(
        _is_fixed(get_child(node, slot, key))
        for slot, key in child_slots(node)
        if isinstance(get_child(node, slot, key), A.ExpressionNode)
    )


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if hasattr(stages, "values") else list(stages)


def _plan(declaration, structures):
    """The :class:`_Buffer` of a declaration that gets a padded element type, or ``None``."""
    found = _buffer_type(declaration)
    if found is None:
        return None
    slot, var_type, element_type, source = found
    if source not in structures or getattr(var_type, "name", None) in _QUEUES:
        return None
    count = len(structures[source].declared)
    try:
        storage = structures[source].element(
            element_type, f"structured buffer {declaration.name}"
        )
    except (_Inexpressible, StructuredLayoutUnsupportedError):
        del structures[source].declared[count:]
        structures[source].cache = {
            key: value
            for key, value in structures[source].cache.items()
            if key in structures[source].kept
        }
        return None
    structures[source].kept = set(structures[source].cache)
    if storage is None:
        return None
    array = _is_buffer_array(slot, var_type)
    qualifiers = {str(item) for item in getattr(declaration, "qualifiers", None) or []}
    wrapper = var_type.element_type if array else var_type
    readonly = (
        "const" in qualifiers
        or getattr(wrapper, "name", None) == "StructuredBuffer"
        or getattr(wrapper, "address_space", None) == "constant"
    )
    return _Buffer(declaration.name, storage, readonly, array)


def _retype(declaration, storage):
    """Give a planned buffer its padded elements, whose layout needs no mark."""
    slot, var_type, _element, _source = _buffer_type(declaration)
    if _is_buffer_array(slot, var_type):
        wrapper = var_type.element_type
        new_type = A.ArrayType(A.NamedType(wrapper.name, [storage.type]), var_type.size)
    elif isinstance(var_type, A.PointerType):
        new_type = A.PointerType(
            storage.type,
            var_type.is_mutable,
            var_type.address_space,
            var_type.access_mode,
            list(var_type.resource_qualifiers),
        )
    elif isinstance(var_type, A.ArrayType):
        new_type = A.ArrayType(storage.type, None)
    else:
        new_type = A.NamedType(var_type.name, [storage.type])
    setattr(declaration, slot, new_type)
    if slot == "var_type":
        declaration.vtype = new_type
    declaration.attributes = [
        attribute
        for attribute in declaration.attributes or []
        if str(getattr(attribute, "name", "")).lower() != "buffer_layout"
    ]


def pad_structured_layouts(program, target) -> int:
    """Give marked buffers padded element types where that reproduces their layout; returns how many."""
    if str(target or "") not in HLSL_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    refuse_unplaced_storage_member_offsets(program, target)
    structures = {
        source: _Structures(program, source)
        for source in sorted(set(_SOURCE_RULES.values()) - {"hlsl"})
    }
    shared, planned = {}, []

    def plan(declaration, scope):
        buffer = _plan(declaration, structures)
        if buffer is not None:
            scope[declaration.name] = buffer
            planned.append((declaration, buffer))
        return buffer

    for declaration in program.global_variables or []:
        plan(declaration, shared)
    scopes = {}
    for stage in _stages(program):
        scope = dict(shared)
        for declaration in getattr(stage, "local_variables", None) or []:
            scope.pop(getattr(declaration, "name", None), None)
            plan(declaration, scope)
        functions = [*(getattr(stage, "local_functions", None) or [])]
        functions.append(getattr(stage, "entry_point", None))
        scopes.update((id(function), scope) for function in functions)
    parameter_plans, visible = {}, {}
    for function in iter_functions(program):
        scope = dict(scopes.get(id(function), shared))
        plans = []
        for parameter in getattr(function, "parameters", None) or []:
            scope.pop(getattr(parameter, "name", None), None)
            plans.append(plan(parameter, scope))
        parameter_plans.setdefault(function.name, []).append(plans)
        visible[id(function)] = scope
    if not planned:
        return 0
    for declaration, buffer in planned:
        _retype(declaration, buffer.storage)
    for source in structures.values():
        for struct in source.declared:
            struct.annotations[PLACED_MEMBERS] = True
        program.structs.extend(source.declared)
    rewriter = _Rewriter(program, target, parameter_plans)
    fresh = None
    for function in iter_functions(program):
        rewriter.buffers = visible[id(function)]
        if getattr(function, "body", None) is None or not rewriter.buffers:
            continue
        fresh = _rename_hiding_locals(program, function, rewriter.buffers, fresh)
        _canonicalize_buffer_calls(function.body, set(rewriter.buffers))
        rewriter.element_arguments.rewrite(function)
        rewriter.statement(function.body)
    helpers = [text for _name, text in sorted(rewriter.helpers.items())]
    if helpers:
        program.functions[0:0] = _parse_helpers(helpers)
    return len(planned)
