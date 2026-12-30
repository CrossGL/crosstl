"""Union members that word storage carries element by element: structures, narrow vectors and partial members.

HLSL, GLSL and SPIR-V have no unions. Their generators keep a source union that carries ``@union_layout`` as one
array of 32-bit words and read each member through a *word view* (:mod:`..codegen.union_layout`): a 32-bit scalar
or vector that covers every word, a ``u8vec4``, or a fixed array of 8- or 16-bit lanes that covers every byte.
Other members are refused, although Metal, CUDA and HIP sources write them routinely:

* a member of structure type, ``union { struct { half d; half m; }; half2 dm; }`` (``block_q4_1`` in ggml);
* a vector of 8- or 16-bit elements, ``half2 dm`` in a four-byte union;
* a vector or scalar that covers part of the storage: ``float3 center`` beside ``float4 data`` (the fourth word
  is the vector's padding in Metal), or ``ushort lo`` beside ``uint word``.

:func:`split_union_word_views` rewrites each such member as one lane-array view per element type, each covering
the whole storage, and rewrites every access to name the element it reads or writes: ``u.dm.x`` is
``u.dm[0]`` on the view ``float16 dm[2]``, ``u.s.m`` is ``u.s[1]``, and a whole read ``u.dm`` is
``f16vec2(u.dm[0], u.dm[1])``. A whole write in statement position becomes one write per element, through a
temporary when the value could read the storage it overwrites. The element at byte offset ``o`` of type ``T`` is
lane ``o / sizeof(T)`` of the view, which is the little-endian byte order ``@union_layout`` requires, so every
access reads and writes exactly the bytes it does in the source.

A structure member is split only when its fields are 8-, 16- or 32-bit scalars, vectors of them, or fixed arrays
of such scalars, and their layout in the union's source language has the size and alignment
``@union_member_layout`` records; any other member keeps its type and the generator's refusal. A member type may be
named through a program-scope type alias (``typedef half ggml_half;``), which the HLSL and GLSL outputs keep. An
access the rewrite cannot express exactly (an increment, a whole write inside an expression, or a member whose union
cannot be determined) raises :class:`UnionWordViewError`.

Word storage has no address for a member, so a program with a pointer to one (``&block->d``) is left to
:mod:`.memory_pointers`, which writes its pointers as offsets into the buffers' words, and is split afterwards
(:func:`split_unions_after_pointers`).
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import _struct_name, call_name, element_type_node, type_from_name
from .memory_pointers import WORD_VIEWS
from .rewrite import child_slots, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .type_aliases import resolve_program_alias_types

__all__ = [
    "UnionWordViewError",
    "split_union_word_views",
    "split_unions_after_pointers",
]

# Marks a program whose unions are split after its pointers are written.
_AFTER_POINTERS = "unions_after_pointers"

_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
# The generators that carry a union as canonical 32-bit words.
_TARGETS = (
    frozenset({"opengl", "glsl", "webgl", "gles", "essl", "vulkan", "spirv"})
    | {"slang", "wgsl", "rust", "mojo"}
    | _HLSL_TARGETS
)

# (kind, bits) -> the CrossGL element spelling of a lane view and of a vector of it.
_ELEMENTS = {
    ("f", 16): ("float16", "f16vec"),
    ("i", 16): ("int16", "i16vec"),
    ("u", 16): ("uint16", "u16vec"),
    ("i", 8): ("int8", "i8vec"),
    ("u", 8): ("uint8", "u8vec"),
    ("f", 32): ("float", "vec"),
    ("i", 32): ("int", "ivec"),
    ("u", 32): ("uint", "uvec"),
}
_NARROW_VECTOR = re.compile(r"([iu])(8|16)vec([234])")
_SWIZZLES = ("xyzw", "rgba", "stpq")
_SWIZZLE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}")
_UPDATES = frozenset({"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="})
_INDEXED_WRITE = re.compile(r"CrossGLMetalVectorIndex_\w+_set")
_BUFFER_READS = frozenset({"buffer_load"})


class UnionWordViewError(TranslationDiagnostic):
    """An access to a union member that word storage cannot carry exactly."""

    def __init__(self, target, union, member, detail):
        self.union_name = union
        self.member_name = member
        super().__init__(
            f"union '{union}' member '{member}' cannot be carried in word storage: {detail}",
            target=target,
            code=f"{CODE_PREFIX}union-word-view-unsupported",
        )


@dataclass(frozen=True)
class _Element:
    view: str
    index: int | None  # None: a scalar view that is the whole single-word storage
    spelling: str


@dataclass
class _Plan:
    """How one decomposed member maps onto views: ``elements`` in constructor order, keyed by component or field."""

    union: str
    member: str
    shape: str  # "vector", "struct", "array" or "scalar"
    constructor: str
    vector_prefix: str = ""
    elements: dict = field(default_factory=dict)
    first: bool = False
    # The fields of a "struct" plan, whose ``elements`` are keyed by (field, component).
    fields: dict = field(default_factory=dict)


def _int(node):
    value = getattr(node, "value", node)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).rstrip("uU")
    return int(text) if text.isdigit() else None


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _layout(node, name, count):
    attribute = _attribute(node, name)
    arguments = list(getattr(attribute, "arguments", None) or [])
    if attribute is None or len(arguments) < count:
        return None
    return [_int(argument) for argument in arguments]


def _type_name(type_node):
    if isinstance(type_node, (A.NamedType, A.PrimitiveType)) and not getattr(
        type_node, "generic_args", None
    ):
        return str(type_node.name)
    if isinstance(type_node, A.VectorType):
        element = _type_name(type_node.element_type)
        return f"{element}{type_node.size}" if element else None
    return None


def _value_shape(type_node, aliases):
    """``(kind, bits, lanes)`` of an 8-, 16- or 32-bit integer or float scalar or vector type, else ``None``."""
    name = _type_name(type_node)
    if name in aliases:
        return _value_shape(aliases[name], {})
    if name is None:
        # ``vector<f16,2>``, as an importer writes the type of an alias.
        arguments = getattr(type_node, "generic_args", None) or []
        if getattr(type_node, "name", None) != "vector" or len(arguments) != 2:
            return None
        element, lanes = _value_shape(arguments[0], aliases), _int(arguments[1])
        if element is None or element[2] != 1 or lanes not in (2, 3, 4):
            return None
        return element[0], element[1], lanes
    if name == "bfloat16":
        return None
    match = _NARROW_VECTOR.fullmatch(name)
    if match:
        return match.group(1), int(match.group(2)), int(match.group(3))
    hub = type_from_name(name)
    if hub is None or (hub.kind, hub.bits) not in _ELEMENTS:
        return None
    return hub.kind, hub.bits, hub.lanes


def _vector_layout(width, lanes, packed, abi):
    """``(size, alignment)`` of a vector of ``lanes`` elements of ``width`` bytes in the union's source language.

    Metal rounds three elements up to four and aligns a vector to its size, unless it is packed (MSL sections 2.2
    and 2.3). CUDA and HIP align three elements like one and other vectors to their size.
    """
    if packed or (lanes == 3 and abi != "metal"):
        return lanes * width, width
    size = (4 if lanes == 3 else lanes) * width
    return size, size


class _Unions:
    """The decomposition plans of the program's ``@union_layout`` structures."""

    def __init__(self, program, plans=True):
        self.aliases = resolve_program_alias_types(program)
        self.structs = {
            node.name: node
            for node in getattr(program, "structs", None) or []
            if isinstance(node, A.StructNode) and node.name
        }
        self.owners = {}
        for struct in self.structs.values():
            for member in struct.members or []:
                if getattr(member, "name", None):
                    self.owners.setdefault(member.name, set()).add(struct.name)
        self.plans = {}
        for struct in self.structs.values() if plans else ():
            self._plan_union(struct)

    def _plan_union(self, struct):
        layout = _layout(struct, "union_layout", 4)
        if layout is None or layout[0] not in (2, 4, 8, 16) or not layout[1]:
            return
        size, abi = layout[0], self._abi(struct)
        names = {member.name for member in struct.members if member.name}
        members = []
        changed = False
        for position, member in enumerate(struct.members):
            plan = self._plan_member(struct.name, member, size, names, abi)
            if plan is None:
                members.append(member)
                continue
            changed = True
            plan.first = position == 0
            self.plans[(struct.name, member.name)] = plan
            members.extend(self._views(plan, member, size))
        if changed:
            struct.members = members

    @staticmethod
    def _abi(struct):
        argument = _attribute(struct, "union_layout").arguments[3]
        name = getattr(argument, "name", getattr(argument, "value", argument))
        return "metal" if str(name).lower() in ("metal", "msl") else str(name).lower()

    def struct_named(self, type_node):
        """The structure ``type_node`` names, directly or through a type alias."""
        name = _struct_name(type_node) or ""
        if name in self.aliases:
            name = _struct_name(self.aliases[name]) or ""
        return self.structs.get(name)

    def _plan_member(self, union, member, size, names, abi):
        if not isinstance(member, A.StructMemberNode) or not member.name:
            return None
        layout = _layout(member, "union_member_layout", 3)
        if layout is None or None in layout[:3]:
            return None
        offset, member_size, alignment = layout[:3]
        if offset < 0 or member_size <= 0 or offset + member_size > size:
            return None
        nested = self.struct_named(member.member_type)
        if nested is not None:
            return self._plan_struct(
                union, member, nested, offset, member_size, alignment, size, names, abi
            )
        shape = _value_shape(member.member_type, self.aliases)
        if shape is None:
            return None
        kind, bits, lanes = shape
        width = bits // 8
        whole = offset == 0 and member_size == size
        if bits == 32 and whole and lanes == size // 4:
            return None  # a 32-bit scalar or vector word view
        if (kind, bits, lanes) == ("u", 8, 4) and whole and size == 4:
            return None  # a u8vec4 byte view
        if offset % width or lanes * width > member_size:
            return None
        spelling, prefix = _ELEMENTS[(kind, bits)]
        if lanes == 1:
            plan = _Plan(union, member.name, "scalar", spelling)
            plan.elements[0] = (spelling, offset)
            return self._name_views(plan, size, names)
        plan = _Plan(union, member.name, "vector", f"{prefix}{lanes}", prefix)
        for lane in range(lanes):
            plan.elements[lane] = (spelling, offset + lane * width)
        return self._name_views(plan, size, names)

    def _plan_struct(
        self, union, member, nested, offset, member_size, alignment, size, names, abi
    ):
        if _attribute(nested, "union_layout") is not None:
            return None
        plan = _Plan(union, member.name, "struct", nested.name)
        cursor, widest = 0, 1
        for nested_member in nested.members or []:
            laid_out = self._plan_field(union, member, nested_member, abi)
            if laid_out is None:
                return None
            sub_plan, spelling, width, count, field_size, field_alignment = laid_out
            cursor = -(-cursor // field_alignment) * field_alignment
            plan.fields[nested_member.name] = sub_plan
            for component in range(count):
                plan.elements[(nested_member.name, component)] = (
                    spelling,
                    offset + cursor + component * width,
                )
            cursor += field_size
            widest = max(widest, field_alignment)
        total = -(-cursor // widest) * widest
        if (
            not plan.elements
            or total != member_size
            or widest != alignment
            or offset % widest
        ):
            return None
        self._name_views(plan, size, names)
        for (name, component), element in plan.elements.items():
            plan.fields[name].elements[component] = element
        return plan

    def _plan_field(self, union, member, nested_member, abi):
        """``(plan, element, element width, elements, size, alignment)`` of a structure's field, or ``None``."""
        if not isinstance(nested_member, A.StructMemberNode) or not nested_member.name:
            return None
        names = {
            str(getattr(attribute, "name", "")).lower()
            for attribute in nested_member.attributes or []
        }
        if names - {"packed"}:
            return None
        type_node, extent = nested_member.member_type, None
        if isinstance(type_node, A.ArrayType):
            type_node, extent = type_node.element_type, _int(type_node.size)
            if not extent or extent < 0:
                return None
        shape = _value_shape(type_node, self.aliases)
        if shape is None:
            return None
        kind, bits, lanes = shape
        spelling, prefix = _ELEMENTS[(kind, bits)]
        width = bits // 8
        label = f"{member.name}.{nested_member.name}"
        if extent is not None:
            if lanes != 1:
                return None
            plan = _Plan(union, label, "array", f"{spelling}[{extent}]")
            return plan, spelling, width, extent, extent * width, width
        if lanes == 1:
            return (
                _Plan(union, label, "scalar", spelling),
                spelling,
                width,
                1,
                width,
                width,
            )
        plan = _Plan(union, label, "vector", f"{prefix}{lanes}", prefix)
        return (
            plan,
            spelling,
            width,
            lanes,
            *_vector_layout(width, lanes, "packed" in names, abi),
        )

    @staticmethod
    def _name_views(plan, size, names):
        spellings = []
        for spelling, _offset in plan.elements.values():
            if spelling not in spellings:
                spellings.append(spelling)
        views = {}
        for spelling in spellings:
            if len(spellings) == 1:
                views[spelling] = plan.member
                continue
            candidate, suffix = f"{plan.member}_{spelling}", 2
            while candidate in names:
                candidate, suffix = f"{plan.member}_{spelling}{suffix}", suffix + 1
            names.add(candidate)
            views[spelling] = candidate
        for key, (spelling, offset) in list(plan.elements.items()):
            width = (
                4
                if spelling in ("float", "int", "uint")
                else int(re.sub(r"\D", "", spelling)) // 8
            )
            index = None if width == 4 and size == 4 else offset // width
            plan.elements[key] = _Element(views[spelling], index, spelling)
        return plan

    @staticmethod
    def _views(plan, member, size):
        views = []
        seen = set()
        for element in plan.elements.values():
            if element.view in seen:
                continue
            seen.add(element.view)
            width = (
                4
                if element.spelling in ("float", "int", "uint")
                else int(re.sub(r"\D", "", element.spelling)) // 8
            )
            view_type = A.NamedType(element.spelling)
            if element.index is not None:
                view_type = A.ArrayType(view_type, _literal(size // width))
            views.append(
                A.StructMemberNode(
                    element.view,
                    view_type,
                    attributes=[
                        A.AttributeNode(
                            "union_member_layout",
                            [_literal(0), _literal(size), _literal(width)],
                        )
                    ],
                    source_location=getattr(member, "source_location", None),
                )
            )
        return views


def _literal(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _side_effect_free(expr):
    """True when evaluating ``expr`` twice reads the same values and writes nothing (memory reads allowed)."""
    if is_pure(expr):
        return True
    if isinstance(expr, A.UnaryOpNode):
        return expr.op not in ("++", "--") and _side_effect_free(expr.operand)
    if isinstance(expr, A.MemberAccessNode):
        return _side_effect_free(expr.object_expr)
    if isinstance(expr, A.PointerAccessNode):
        return _side_effect_free(expr.pointer_expr)
    if isinstance(expr, A.ArrayAccessNode):
        return _side_effect_free(expr.array_expr) and _side_effect_free(expr.index_expr)
    if isinstance(expr, A.FunctionCallNode):
        name = getattr(expr.function, "name", expr.function)
        return name in _BUFFER_READS and all(
            _side_effect_free(argument) for argument in expr.arguments or []
        )
    return False


class _Rewriter(ScopedWalker):
    def __init__(self, program, unions, target):
        super().__init__(program)
        self.unions = unions
        self.target = target
        self.generated = set()
        self.temporaries = 0
        self.changed = 0

    # Resolution ----------------------------------------------------------------------------------------------
    def _struct_of(self, expr):
        """The structure name of ``expr``'s value, following pointers, buffers and buffer reads; ``None`` if unknown."""
        type_node = self._type_of(expr)
        struct = self.unions.struct_named(type_node) if type_node is not None else None
        return struct.name if struct is not None else None

    def _type_of(self, expr):
        if isinstance(expr, A.IdentifierNode):
            return self.scope.lookup(expr.name)
        if isinstance(expr, A.UnaryOpNode) and expr.op == "*":
            base = self._type_of(expr.operand)
            return element_type_node(base) if base is not None else None
        if isinstance(expr, A.ArrayAccessNode):
            base = self._type_of(expr.array_expr)
            return element_type_node(base) if base is not None else None
        if isinstance(expr, (A.MemberAccessNode, A.PointerAccessNode)):
            inner = expr.object_expr if isinstance(expr, A.MemberAccessNode) else None
            if inner is None:
                pointer = self._type_of(expr.pointer_expr)
                base = element_type_node(pointer) if pointer is not None else None
            else:
                base = self._type_of(inner)
            struct = self.unions.struct_named(base)
            for member in getattr(struct, "members", None) or []:
                if getattr(member, "name", None) == expr.member:
                    return member.member_type
            return None
        if isinstance(expr, A.FunctionCallNode):
            name = getattr(expr.function, "name", expr.function)
            if name in _BUFFER_READS and expr.arguments:
                base = self._type_of(expr.arguments[0])
                return element_type_node(base) if base is not None else None
        return None

    def _plan(self, expr):
        """The plan of a decomposed member ``expr`` reads (``object.member``), or ``None``."""
        if not isinstance(expr, A.MemberAccessNode) or id(expr) in self.generated:
            return None
        candidates = {
            union
            for union in self.unions.owners.get(expr.member, ())
            if (union, expr.member) in self.unions.plans
        }
        if not candidates:
            return None
        union = self._struct_of(expr.object_expr)
        if union is not None:
            return self.unions.plans.get((union, expr.member))
        owners = self.unions.owners[expr.member]
        if len(owners) == 1 and not _SWIZZLE.fullmatch(expr.member):
            return self.unions.plans[(next(iter(owners)), expr.member)]
        union = sorted(candidates)[0]
        raise UnionWordViewError(
            self.target,
            union,
            expr.member,
            "the union of this access cannot be determined",
        )

    def _resolve(self, expr):
        """``(plan, access)``: the decomposed member or field ``expr`` names, and its access to the union."""
        if isinstance(expr, A.MemberAccessNode):
            outer = self._plan(expr.object_expr)
            if outer is not None and outer.shape == "struct":
                if expr.member not in outer.fields:
                    self._refuse(
                        outer,
                        f"field '{expr.member}' is not a field of '{outer.constructor}'",
                    )
                return outer.fields[expr.member], expr.object_expr
        plan = self._plan(expr)
        return (plan, expr) if plan is not None else None

    def _refuse(self, plan, detail):
        raise UnionWordViewError(self.target, plan.union, plan.member, detail)

    # Construction --------------------------------------------------------------------------------------------
    def _element(self, base, element):
        view = A.MemberAccessNode(clone(base), element.view)
        self.generated.add(id(view))
        if element.index is None:
            return view
        return A.ArrayAccessNode(view, _literal(element.index))

    def _value(self, plan, base):
        """The whole value of the member or field ``plan`` describes."""
        if plan.shape != "struct":
            return self._construct(
                plan, base, plan.constructor, list(plan.elements.values())
            )
        if len(plan.elements) > 1 and not _side_effect_free(base):
            self._refuse(
                plan, "a whole read evaluates the containing expression more than once"
            )
        return A.FunctionCallNode(
            A.IdentifierNode(plan.constructor),
            [self._value(sub_plan, base) for sub_plan in plan.fields.values()],
        )

    def _construct(self, plan, base, spelling, elements):
        if plan.shape == "array":
            if not _side_effect_free(base):
                self._refuse(
                    plan,
                    "a whole read evaluates the containing expression more than once",
                )
            return A.ArrayLiteralNode(
                [self._element(base, element) for element in elements]
            )
        if len(elements) == 1:
            return self._element(base, elements[0])
        if not _side_effect_free(base):
            self._refuse(
                plan, "a whole read evaluates the containing expression more than once"
            )
        return A.FunctionCallNode(
            A.IdentifierNode(spelling),
            [self._element(base, element) for element in elements],
        )

    def _components(self, plan, text):
        for letters in _SWIZZLES:
            if all(letter in letters for letter in text):
                indices = [letters.index(letter) for letter in text]
                if all(index in plan.elements for index in indices):
                    return indices
        return None

    # Rewriting -----------------------------------------------------------------------------------------------
    def _access(self, expr, role):
        """The replacement of an access through a decomposed member, after rewriting its operands; or ``None``."""
        outer, found = expr, None
        if isinstance(expr, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)):
            found = self._resolve(
                expr.object_expr
                if isinstance(expr, A.MemberAccessNode)
                else (
                    expr.vector_expr
                    if isinstance(expr, A.SwizzleNode)
                    else expr.array_expr
                )
            )
        if found is None or found[0].shape == "struct":
            outer, found = None, self._resolve(expr)
            if found is None:
                return None
        plan, inner = found
        if isinstance(outer, A.ArrayAccessNode) and plan.shape not in (
            "vector",
            "array",
        ):
            return None
        self._walk_slot(inner, "object_expr", None)
        base = inner.object_expr
        if outer is None:
            if role != "value" and plan.shape == "scalar":
                self.changed += 1
                return self._checked(plan, role, self._element(base, plan.elements[0]))
            if role != "value":
                self._refuse(
                    plan,
                    f"a whole-member {role} needs one write per element in statement position",
                )
            self.changed += 1
            return self._value(plan, base)
        if isinstance(outer, A.ArrayAccessNode):
            self._walk_slot(outer, "index_expr", None)
            first = plan.elements[0]
            if first.index is None:
                if not _side_effect_free(outer.index_expr):
                    self._refuse(plan, "the index of its only element has side effects")
                self.changed += 1
                return self._checked(plan, role, self._element(base, first))
            index = outer.index_expr
            if first.index:
                index = A.BinaryOpNode(index, "+", _literal(first.index))
            view = A.MemberAccessNode(clone(base), first.view)
            self.generated.add(id(view))
            self.changed += 1
            return self._checked(plan, role, A.ArrayAccessNode(view, index))
        text = (
            outer.member if isinstance(outer, A.MemberAccessNode) else outer.components
        )
        indices = self._components(plan, text) if plan.shape == "vector" else None
        if indices is None:
            self._refuse(
                plan, f"'.{text}' does not select components of '{plan.constructor}'"
            )
        if len(indices) > 1 and role != "value":
            self._refuse(
                plan, f"a {role} of the swizzle '.{text}' is not a single element"
            )
        self.changed += 1
        elements = [plan.elements[index] for index in indices]
        spelling = f"{plan.vector_prefix}{len(elements)}"
        return self._checked(
            plan, role, self._construct(plan, base, spelling, elements)
        )

    def _checked(self, plan, role, replacement):
        if role in ("address", "update"):
            self._refuse(
                plan, f"an element of the member has no {role} in word storage"
            )
        return replacement

    @staticmethod
    def _role(parent, field_name):
        if isinstance(parent, A.AssignmentNode) and field_name in ("target", "left"):
            return "write"
        if isinstance(parent, A.UnaryOpNode):
            if parent.op == "&":
                return "address"
            if parent.op in ("++", "--"):
                return "update"
        return "value"

    def _expand_update(self, assignment):
        """Write ``element op= value`` as ``element = element op value`` when one element is updated.

        The storage holds the element's bits, so no target has an lvalue of its type; only a 32-bit unsigned element
        is a storage word itself and keeps the update.
        """
        target = assignment.target
        if assignment.operator not in _UPDATES or not _side_effect_free(target):
            return
        found, component = self._resolve(target), None
        if found is None or found[0].shape == "struct":
            if isinstance(target, A.MemberAccessNode):
                found, component = self._resolve(target.object_expr), target.member
            elif isinstance(target, A.SwizzleNode):
                found, component = self._resolve(target.vector_expr), target.components
            elif isinstance(target, A.ArrayAccessNode):
                found = self._resolve(target.array_expr)
            if found is None or found[0].shape not in ("vector", "array"):
                return
        elif found[0].shape != "scalar":
            return
        if component is not None and len(component) != 1:
            return
        spelling = next(iter(found[0].elements.values())).spelling
        if spelling == "uint":
            return
        updated = A.BinaryOpNode(
            clone(target), assignment.operator[:-1], assignment.value
        )
        updated = A.FunctionCallNode(A.IdentifierNode(spelling), [updated])
        set_child(assignment, "value", None, updated)
        assignment.operator = "="

    def _write_indexed_component(self, statement):
        """Write the importer's ``CrossGLMetalVectorIndex_f16vec2_set(u.h, i, x)`` as ``u.h[i] = x``."""
        called = statement.expression
        if (
            isinstance(called, A.FunctionCallNode)
            and _INDEXED_WRITE.fullmatch(call_name(called) or "")
            and len(called.arguments or []) == 3
        ):
            vector, index, value = called.arguments
            found = self._resolve(vector)
            if found is not None and found[0].shape == "vector":
                target = A.ArrayAccessNode(vector, index)
                statement.expression = A.AssignmentNode(target, value, "=")

    def _whole_write(self, statement):
        """One write per element for ``object.member = value;``, in a block; ``None`` for other statements."""
        assignment = statement
        if isinstance(statement, A.ExpressionStatementNode):
            self._write_indexed_component(statement)
            assignment = statement.expression
        if not isinstance(assignment, A.AssignmentNode):
            return None
        if assignment.operator != "=":
            self._expand_update(assignment)
            return None
        found = self._resolve(assignment.target)
        if found is None:
            return None
        plan, inner = found
        self._walk_slot(inner, "object_expr", None)
        self._walk_slot(assignment, "value", None)
        base, value = inner.object_expr, assignment.value
        if plan.shape == "scalar" and inner is not assignment.target:
            self.changed += 1
            place = self._element(base, plan.elements[0])
            set_child(assignment, "target", None, place)
            return statement
        if not _side_effect_free(base):
            self._refuse(
                plan, "a whole write evaluates the containing expression more than once"
            )
        statements = []
        if not isinstance(value, (A.IdentifierNode, A.LiteralNode)):
            self.temporaries += 1
            name = f"crossgl_union_value{self.temporaries}"
            while self.scope.is_declared(name):
                self.temporaries += 1
                name = f"crossgl_union_value{self.temporaries}"
            statements.append(
                A.VariableNode(name, A.NamedType(plan.constructor), initial_value=value)
            )
            value = A.IdentifierNode(name)
        for key, element in plan.elements.items():
            source, component = clone(value), key
            part = plan
            if plan.shape == "struct":
                name, component = key
                part = plan.fields[name]
                source = A.MemberAccessNode(source, name)
            if part.shape == "vector":
                source = A.MemberAccessNode(source, "xyzw"[component])
            elif part.shape == "array":
                source = A.ArrayAccessNode(source, _literal(component))
            target = self._element(base, element)
            statements.append(
                A.ExpressionStatementNode(A.AssignmentNode(target, source, "="))
            )
        self.changed += 1
        return A.BlockNode(statements)

    def _refuse_union_initializers(self, node):
        if isinstance(node, (A.FunctionCallNode, A.ConstructorNode)):
            callee = (
                getattr(node.function, "name", node.function)
                if isinstance(node, A.FunctionCallNode)
                else _type_name(node.constructor_type)
            )
            if node.arguments:
                for (union, _member), plan in self.unions.plans.items():
                    if union == callee and plan.first:
                        self._refuse(
                            plan,
                            "a union initializer initializes the first member, which is split",
                        )

    def _walk_slot(self, parent, field_name, key):
        child = get_child(parent, field_name, key)
        if child is None or id(child) in self.generated:
            return
        replacement = self._access(child, self._role(parent, field_name))
        if replacement is not None:
            set_child(parent, field_name, key, replacement)
            return
        self._walk(child)

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        self._refuse_union_initializers(node)
        for field_name, key in list(child_slots(node)):
            if (
                isinstance(node, (A.BlockNode, A.CaseNode))
                and field_name == "statements"
            ):
                split = self._whole_write(get_child(node, field_name, key))
                if split is not None:
                    set_child(node, field_name, key, split)
                    continue
            self._walk_slot(node, field_name, key)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()


def _points_at_a_member(program, target):
    """Whether ``program`` takes the address of a member and the rewrite refuses it."""
    if not any(
        isinstance(node, A.UnaryOpNode)
        and node.op == "&"
        and isinstance(node.operand, (A.MemberAccessNode, A.ArrayAccessNode))
        for node in program.walk()
    ):
        return False
    tried = copy.deepcopy(program)
    unions = _Unions(tried)
    try:
        _Rewriter(tried, unions, target).run_program()
    except UnionWordViewError:
        return True
    return False


def split_unions_after_pointers(program, target) -> None:
    """:func:`split_union_word_views` for a program it left to :mod:`.memory_pointers` first."""
    if program.annotations.pop(_AFTER_POINTERS, False):
        split_union_word_views(program, target, pointers_written=True)


def split_union_word_views(program, target, pointers_written=False) -> int:
    """Split the union members word storage cannot carry into lane views for ``target``; returns the rewrites."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    if not any(
        _attribute(node, "union_layout") is not None
        for node in getattr(program, "structs", None) or []
    ):
        return 0
    if not pointers_written and _points_at_a_member(program, str(target)):
        program.annotations[WORD_VIEWS] = program.annotations[_AFTER_POINTERS] = True
        return 0
    unions = _Unions(program)
    if not unions.plans:
        return 0
    rewriter = _Rewriter(program, unions, str(target))
    rewriter.run_program()
    return rewriter.changed + len(unions.plans)
