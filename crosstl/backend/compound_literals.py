"""C compound literals, ``(T){...}``, written as one CrossGL value.

C11 6.5.2.5 gives a compound literal the value of an object of type ``T`` initialized from its brace list by the
rules of 6.7.9:

* positional elements fill the subobjects in declaration order (6.7.9p17);
* a nested aggregate may be written without its own braces, so ``(struct Outer){1.0f, 2, 3.0f}`` fills ``Outer.p``
  from the first two values (brace elision, 6.7.9p20);
* a designator, ``.m`` or ``[i]``, moves the position, and initialization continues with the subobject after the
  designated one (6.7.9p17);
* a later initializer of a subobject overrides an earlier one (6.7.9p19);
* every subobject that no element names is zero (6.7.9p10 and p21).

The OpenCL C, HIP and CUDA importers used to wrap the brace list in a constructor call, ``Pair({3.0f, 2})``, which no
target accepts (#3570). :class:`CompoundLiteralMixin` builds the initialized object first and writes it as CrossGL: a
structure or a vector as its constructor with one argument per member or component, an array member as a brace list
and a top-level array as ``T[N](...)``. A value is converted to its member's type, and an omitted subobject is
written as its zero value. A list the resolver cannot place exactly is refused through ``refuse_import``.
"""

from __future__ import annotations

import re

from .common_ast import (
    BinaryOpNode,
    CastNode,
    DesignatedInitializerNode,
    FunctionCallNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["CompoundLiteralMixin"]

_SCALARS = frozenset(
    {"bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "f32", "f64"}
)
_VECTOR = re.compile(r"vec(?P<count>[1-4])<(?P<element>[a-z0-9]+)>")
_ARRAY = re.compile(r"array<(?P<element>.+), *(?P<extent>[^,<>]+)>")
_UNSIZED_ARRAY = re.compile(r"array<(?P<element>[^,]+)>")
_POINTER_ARRAY = re.compile(r"array<ptr<.*>")
_FLOAT_LITERAL = re.compile(r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?[fF]?")
_INT_LITERAL = re.compile(r"(?:0[xX][0-9a-fA-F]+|\d+)")
_SUFFIXED_LITERAL = re.compile(
    r"(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?[a-zA-Z]*"
)
_COMPONENTS = ("x", "y", "z", "w")
_MAX_SUBOBJECTS = 4096


def _integer(text):
    """The value of a C integer literal without a suffix (decimal, octal or hexadecimal), or ``None``."""
    if not _INT_LITERAL.fullmatch(text):
        return None
    if len(text) > 1 and text[0] == "0" and text[1] not in "xX":
        return int(text, 8) if set(text) <= set("01234567") else None
    return int(text, 0)


class _CompoundLiteralRefusal(Exception):
    """A compound literal's brace list cannot be placed exactly; the message is the reason.

    Raised and caught inside this module: ``format_compound_literal`` turns it into the importer's typed refusal.
    """


class _Slot:
    """One subobject of the literal: its CrossGL type, its subobjects, and the expression that initializes it whole."""

    __slots__ = ("kind", "type", "record", "children", "names", "defaults", "value")

    def __init__(
        self, kind, type_name, record=None, children=(), names=(), defaults=()
    ):
        self.kind = kind
        self.type = type_name
        self.record = record
        self.children = list(children)
        self.names = list(names)
        self.defaults = list(defaults) or [False] * len(self.children)
        self.value = None

    def placed(self):
        return self.value is not None or any(child.placed() for child in self.children)

    def clear(self):
        self.value = None
        for child in self.children:
            child.clear()


class CompoundLiteralMixin:
    """``format_compound_literal`` for an importer whose casts can hold a brace list.

    The importer supplies ``compound_literal_crossgl_type`` (a source or CrossGL type name to its CrossGL spelling),
    ``compound_literal_record`` (a type name to its record definition, or ``None``) and ``lookup_variable_type``,
    and may supply ``compound_literal_expression_record`` (the record an expression's value has).
    ``COMPOUND_LITERAL_AGGREGATE_VECTORS`` says whether a vector type is a structure whose components take part in
    brace elision, as CUDA's and HIP's ``float2`` are; an OpenCL C vector is a single value, so a scalar initializes
    the whole vector (OpenCL C 3.0 section 6.4.5, implicit conversions).
    """

    COMPOUND_LITERAL_AGGREGATE_VECTORS = True

    def is_value_compound_literal(self, node):
        """Whether ``node`` is a compound literal of a value type, which :meth:`format_compound_literal` writes.

        An array of pointers, such as the ``(void*[]){&data, &n}`` that host code passes to ``cudaLaunchKernel``,
        keeps the importer's ``array<ptr<void>>({...})`` form, which the launch-argument import reads.
        """
        if not isinstance(node.expression, InitializerListNode):
            return False
        crossgl = self.compound_literal_crossgl_type(str(node.target_type).strip())
        return not _POINTER_ARRAY.fullmatch(crossgl)

    def format_compound_literal(self, node):
        source_type = str(node.target_type).strip()
        elements = list(node.expression.elements or [])
        try:
            slot = self.compound_literal_slot(
                self.compound_literal_sized_type(source_type, elements), [0]
            )
            self.compound_literal_fill_braced(slot, elements)
            if slot.kind == "array":
                return self.compound_literal_top_array(slot)
            return self.compound_literal_emit(slot)
        except _CompoundLiteralRefusal as refusal:
            return self.refuse_import(
                f"compound literal ({source_type}){{...}}: {refusal}",
                placeholder=f"{self.compound_literal_crossgl_type(source_type)}()",
            )

    # Building the object -------------------------------------------------------------------------------------------

    def compound_literal_sized_type(self, source_type, elements):
        """Give ``(T[]){...}`` the extent C deduces from its list: one past the last element it initializes."""
        crossgl = self.compound_literal_crossgl_type(source_type)
        unsized = _UNSIZED_ARRAY.fullmatch(crossgl)
        if unsized is None:
            return source_type
        element = unsized.group("element").strip()
        bound = len(elements)
        for item in elements:
            if isinstance(item, DesignatedInitializerNode) and item.designators:
                kind, target = item.designators[0]
                index = (
                    _integer(str(self.visit(target)).strip())
                    if kind == "index"
                    else None
                )
                if index is None:
                    raise _CompoundLiteralRefusal(
                        "a designator in an array of unknown size is not an integer literal"
                    )
                bound = max(bound, index + 1)
        probe = self.compound_literal_slot(f"array<{element}, {bound}>", [0])
        self.compound_literal_fill_braced(probe, elements)
        placed = [index for index, child in enumerate(probe.children) if child.placed()]
        if not placed:
            raise _CompoundLiteralRefusal("an array of unknown size has no initializer")
        return f"array<{element}, {placed[-1] + 1}>"

    def compound_literal_slot(self, type_name, budget):
        budget[0] += 1
        if budget[0] > _MAX_SUBOBJECTS:
            raise _CompoundLiteralRefusal(
                f"the object has more than {_MAX_SUBOBJECTS} subobjects"
            )
        crossgl = self.compound_literal_crossgl_type(type_name)
        array = _ARRAY.fullmatch(crossgl)
        if array is not None:
            extent = _integer(array.group("extent").strip())
            if extent is None:
                raise _CompoundLiteralRefusal(
                    f"the extent of array type '{crossgl}' is not an integer literal"
                )
            element = array.group("element").strip()
            children = [
                self.compound_literal_slot(element, budget) for _ in range(extent)
            ]
            return _Slot("array", crossgl, children=children)
        if crossgl.startswith("array<"):
            raise _CompoundLiteralRefusal(f"array type '{crossgl}' has no extent")
        vector = _VECTOR.fullmatch(crossgl)
        if vector is not None:
            element = vector.group("element")
            count = int(vector.group("count"))
            children = [
                self.compound_literal_slot(element, budget) for _ in range(count)
            ]
            return _Slot(
                "vector", crossgl, children=children, names=_COMPONENTS[:count]
            )
        if crossgl in _SCALARS:
            return _Slot("scalar", crossgl)
        if self.compound_literal_is_enumeration(crossgl):
            return _Slot("enumeration", crossgl)
        record = self.compound_literal_record(type_name)
        if record is None and crossgl != type_name:
            record = self.compound_literal_record(crossgl)
        if record is None:
            raise _CompoundLiteralRefusal(
                f"type '{crossgl}' is not a scalar, vector, array or declared structure"
            )
        if getattr(record, "is_union", False):
            return _Slot("union", crossgl, record=record)
        self.compound_literal_check_record(record)
        members = self.compound_literal_record_members(record)
        children = [
            self.compound_literal_slot(
                self.compound_literal_member_type(record, member), budget
            )
            for member in members
        ]
        return _Slot(
            "record",
            crossgl,
            record=record,
            children=children,
            names=[member.name for member in members],
            defaults=[getattr(member, "value", None) is not None for member in members],
        )

    def compound_literal_check_record(self, record):
        name = getattr(record, "name", None) or "anonymous"
        if getattr(record, "base_classes", None):
            raise _CompoundLiteralRefusal(f"'{name}' has base classes")
        for member in getattr(record, "members", None) or []:
            if isinstance(member, FunctionNode) and (
                getattr(member, "is_record_constructor", False)
                or getattr(member, "is_inherited_constructor", False)
                or (
                    getattr(member, "name", None) == name
                    and not getattr(member, "return_type", "")
                )
            ):
                raise _CompoundLiteralRefusal(f"'{name}' declares a constructor")
            if isinstance(member, VariableNode) and hasattr(member, "bitfield_width"):
                raise _CompoundLiteralRefusal(f"'{name}' has a bit-field member")

    def compound_literal_record_members(self, record):
        return [
            member
            for member in getattr(record, "members", None) or []
            if isinstance(member, VariableNode)
            and "static" not in set(getattr(member, "qualifiers", None) or [])
        ]

    def compound_literal_member_type(self, record, member):
        return getattr(member, "vtype", "")

    def compound_literal_is_aggregate(self, slot):
        if slot.kind == "vector":
            return self.COMPOUND_LITERAL_AGGREGATE_VECTORS
        return slot.kind in ("record", "array")

    # Placing the elements ------------------------------------------------------------------------------------------

    def compound_literal_fill(self, slot, elements):
        """Initialize aggregate ``slot`` from the elements of one brace list (C11 6.7.9p17-p21)."""
        cursor = [0]
        for element in elements:
            value = element
            if isinstance(element, DesignatedInitializerNode):
                cursor = self.compound_literal_designated_path(
                    slot, element.designators
                )
                value = element.value
            if not cursor or cursor[0] >= len(slot.children):
                raise _CompoundLiteralRefusal(
                    f"more initializers than '{slot.type}' has subobjects"
                )
            cursor = self.compound_literal_place(slot, cursor, value)
            cursor = self.compound_literal_advance(slot, cursor)

    def compound_literal_designated_path(self, slot, designators):
        path, current = [], slot
        for kind, target in designators or ():
            if current.value is not None:
                raise _CompoundLiteralRefusal(
                    f"a designator changes part of '{current.type}' after the whole value was given"
                )
            if (
                kind == "field"
                and target in current.names
                and self.compound_literal_is_aggregate(current)
            ):
                index = current.names.index(target)
            elif kind == "index" and current.kind == "array":
                text = str(self.visit(target)).strip()
                index = _integer(text)
                if index is None:
                    raise _CompoundLiteralRefusal(
                        f"array designator [{text}] is not an integer literal"
                    )
                if index >= len(current.children):
                    raise _CompoundLiteralRefusal(
                        f"array designator [{text}] is outside '{current.type}'"
                    )
            else:
                spelled = f".{target}" if kind == "field" else f"[{target}]"
                raise _CompoundLiteralRefusal(
                    f"designator '{spelled}' names no subobject of '{current.type}'"
                )
            path.append(index)
            current = current.children[index]
        if not path:
            raise _CompoundLiteralRefusal("a designated initializer has no designator")
        return path

    def compound_literal_at(self, slot, path):
        for index in path:
            if slot.value is not None:
                raise _CompoundLiteralRefusal(
                    f"an initializer changes part of '{slot.type}' after the whole value was given"
                )
            slot = slot.children[index]
        return slot

    def compound_literal_place(self, slot, cursor, value):
        """Store ``value`` at ``cursor``, descending through aggregates for brace elision; return the stored path."""
        cursor = list(cursor)
        target = self.compound_literal_at(slot, cursor)
        if isinstance(value, InitializerListNode):
            self.compound_literal_fill_braced(target, list(value.elements or []))
            return cursor
        while self.compound_literal_is_aggregate(target):
            kind = self.compound_literal_expression_kind(value)
            if kind is not None and kind == self.compound_literal_slot_kind(target):
                target.clear()
                target.value = value
                return cursor
            if kind is None:
                raise _CompoundLiteralRefusal(
                    f"cannot tell whether '{self.visit(value)}' initializes '{target.type}' "
                    "or its first member; write the member's braces"
                )
            if not target.children:
                raise _CompoundLiteralRefusal(
                    f"'{target.type}' has no members to initialize"
                )
            cursor.append(0)
            target = target.children[0]
        self.compound_literal_check_leaf(target, value)
        target.value = value
        return cursor

    def compound_literal_check_leaf(self, target, value):
        kind = self.compound_literal_expression_kind(value)
        if target.kind == "union":
            if kind == ("record", id(target.record)):
                return
            raise _CompoundLiteralRefusal(
                f"'{self.visit(value)}' may initialize a member of union '{target.type}'"
            )
        if kind is None or kind[0] == "scalar":
            return
        if target.kind == "vector" and kind[0] == "vector":
            return
        raise _CompoundLiteralRefusal(
            f"'{self.visit(value)}' cannot initialize '{target.type}'"
        )

    def compound_literal_fill_braced(self, target, elements):
        target.clear()
        if target.kind == "union":
            # :mod:`.union_initializers` has replaced every list that names one member with a value.
            raise _CompoundLiteralRefusal(
                f"'{target.type}' is a union, and its list does not give one member a value without braces"
            )
        if target.kind == "vector" and not self.COMPOUND_LITERAL_AGGREGATE_VECTORS:
            self.compound_literal_fill_vector(target, elements)
        elif self.compound_literal_is_aggregate(target):
            self.compound_literal_fill(target, elements)
        elif len(elements) > 1:
            raise _CompoundLiteralRefusal(
                f"more than one initializer for '{target.type}'"
            )
        elif elements:
            if isinstance(
                elements[0], (InitializerListNode, DesignatedInitializerNode)
            ):
                raise _CompoundLiteralRefusal(f"nested braces for '{target.type}'")
            self.compound_literal_check_leaf(target, elements[0])
            target.value = elements[0]

    def compound_literal_fill_vector(self, target, elements):
        """A braced vector that is not an aggregate needs one scalar per component (OpenCL C; clang rejects fewer)."""
        if len(elements) != len(target.children) or any(
            isinstance(element, (InitializerListNode, DesignatedInitializerNode))
            for element in elements
        ):
            raise _CompoundLiteralRefusal(
                f"a brace list for '{target.type}' needs exactly one value per component"
            )
        for child, element in zip(target.children, elements):
            self.compound_literal_check_leaf(child, element)
            child.value = element

    def compound_literal_advance(self, slot, cursor):
        cursor = list(cursor)
        while cursor:
            cursor[-1] += 1
            parent = self.compound_literal_at(slot, cursor[:-1])
            if cursor[-1] < len(parent.children) or len(cursor) == 1:
                return cursor
            cursor.pop()
        return cursor

    # Expression kinds, for brace elision ---------------------------------------------------------------------------

    def compound_literal_slot_kind(self, slot):
        if slot.kind in ("record", "union"):
            return ("record", id(slot.record))
        return (slot.kind, slot.type)

    def compound_literal_type_kind(self, type_name):
        if not isinstance(type_name, str) or not type_name.strip():
            return None
        crossgl = self.compound_literal_crossgl_type(type_name)
        if crossgl in _SCALARS:
            return ("scalar", crossgl)
        if _VECTOR.fullmatch(crossgl):
            return ("vector", crossgl)
        if "*" in type_name or crossgl.startswith(("ptr<", "array<")):
            return None
        record = self.compound_literal_record(type_name)
        if record is None and crossgl != type_name:
            record = self.compound_literal_record(crossgl)
        return ("record", id(record)) if record is not None else None

    def compound_literal_is_enumeration(self, crossgl):
        """Whether the program declares ``crossgl`` as an enumeration, whose values are integers."""
        return crossgl in getattr(self, "enumeration_names", ())

    def compound_literal_expression_record(self, expression):
        return None

    def compound_literal_expression_kind(self, expression):
        """The kind of value ``expression`` has: a scalar, a vector type, a record, or ``None`` when unknown."""
        record = getattr(expression, "constructed_union", None)
        if record is None:
            record = self.compound_literal_expression_record(expression)
        if record is not None:
            return ("record", id(record))
        if isinstance(expression, str):
            text = expression.strip()
            if (
                text in ("true", "false")
                or _SUFFIXED_LITERAL.fullmatch(text)
                or text.startswith("'")
            ):
                return ("scalar", None)
            return self.compound_literal_type_kind(self.lookup_variable_type(text))
        if isinstance(expression, CastNode):
            return self.compound_literal_type_kind(str(expression.target_type))
        if isinstance(expression, FunctionCallNode) and isinstance(
            expression.name, str
        ):
            name = expression.name.strip()
            make_vector = re.fullmatch(r"make_([a-z]+[1-4])", name)
            return self.compound_literal_type_kind(
                make_vector.group(1) if make_vector else name
            )
        if isinstance(expression, MemberAccessNode):
            parent = self.compound_literal_expression_kind(expression.object)
            if (
                parent is not None
                and parent[0] == "vector"
                and len(str(expression.member)) == 1
            ):
                return ("scalar", None)
            return None
        if isinstance(expression, UnaryOpNode):
            operand = self.compound_literal_expression_kind(expression.operand)
            return (
                ("scalar", None)
                if operand is not None and operand[0] == "scalar"
                else None
            )
        if isinstance(expression, BinaryOpNode):
            kinds = [
                self.compound_literal_expression_kind(side)
                for side in (expression.left, expression.right)
            ]
            if all(kind is not None and kind[0] == "scalar" for kind in kinds):
                return ("scalar", None)
            return None
        if isinstance(expression, TernaryOpNode):
            left = self.compound_literal_expression_kind(expression.true_expr)
            right = self.compound_literal_expression_kind(expression.false_expr)
            if left is not None and left == right:
                return left
            if left and right and left[0] == right[0] == "scalar":
                return ("scalar", None)
        return None

    # Writing the object --------------------------------------------------------------------------------------------

    def compound_literal_emit(self, slot):
        if slot.value is not None:
            return self.compound_literal_emit_value(slot, slot.value)
        if slot.kind == "scalar":
            return self.compound_literal_zero(slot.type)
        if slot.kind == "enumeration":
            return "0"
        if slot.kind == "array":
            return (
                "{"
                + ", ".join(
                    self.compound_literal_emit(child) for child in slot.children
                )
                + "}"
            )
        if slot.kind == "union":
            raise _CompoundLiteralRefusal(f"union '{slot.type}' has no initializer")
        if slot.kind == "vector" and not slot.placed():
            return f"{slot.type}({self.compound_literal_zero(slot.children[0].type)})"
        for name, child, has_default in zip(slot.names, slot.children, slot.defaults):
            if has_default and not child.placed():
                raise _CompoundLiteralRefusal(
                    f"member '{name}' of '{slot.type}' is omitted and has a default member initializer"
                )
        arguments = ", ".join(
            self.compound_literal_emit(child) for child in slot.children
        )
        return f"{slot.type}({arguments})"

    def compound_literal_top_array(self, slot):
        if slot.value is not None:
            raise _CompoundLiteralRefusal(
                f"an array of type '{slot.type}' cannot be initialized from one value"
            )
        element = slot.children[0] if slot.children else None
        if element is None or element.kind == "array":
            raise _CompoundLiteralRefusal(
                f"array type '{slot.type}' is empty or has more than one dimension"
            )
        arguments = ", ".join(
            self.compound_literal_emit(child) for child in slot.children
        )
        return f"{element.type}[{len(slot.children)}]({arguments})"

    def compound_literal_emit_value(self, slot, value):
        if isinstance(value, str) and value.lstrip().startswith('"'):
            raise _CompoundLiteralRefusal(
                f"string literal {value} initializes '{slot.type}'"
            )
        text = str(self.visit(value)).strip()
        kind = self.compound_literal_expression_kind(value)
        if slot.kind == "scalar":
            if kind == ("scalar", slot.type) or self.compound_literal_literal_fits(
                slot.type, text
            ):
                return text
            return f"{slot.type}({text})"
        if slot.kind == "enumeration" and (kind is None or kind[0] == "scalar"):
            return text
        if kind == self.compound_literal_slot_kind(slot):
            return text
        if slot.kind == "vector":
            return f"{slot.type}({text})"
        raise _CompoundLiteralRefusal(f"'{text}' cannot initialize '{slot.type}'")

    @staticmethod
    def compound_literal_literal_fits(type_name, text):
        if type_name == "f32":
            return bool(_FLOAT_LITERAL.fullmatch(text))
        if type_name == "i32":
            value = _integer(text)
            return (
                value is not None
                and value <= 0x7FFFFFFF
                and not (len(text) > 1 and text[0] == "0")
            )
        if type_name == "bool":
            return text in ("true", "false")
        return False

    @staticmethod
    def compound_literal_zero(type_name):
        if type_name == "bool":
            return "false"
        if type_name == "f32":
            return "0.0f"
        if type_name == "i32":
            return "0"
        return f"{type_name}(0)"
