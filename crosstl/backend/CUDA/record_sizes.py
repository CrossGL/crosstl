"""``sizeof``, ``alignof`` and ``offsetof`` of the structures of a CUDA or HIP program.

The targets place the members of a structure differently, so a size asked of them would not be the one the program
means. :func:`fold_record_sizes` writes the number that CUDA's and HIP's compilers compute: the layout of the Itanium
C++ ABI for a 64-bit host, with the alignments of the vector types in ``vector_types.h`` (``float3`` keeps the alignment
of ``float``, ``float4`` has 16 bytes). What it does not know stays a call, which the importers and the target refuse: a
structure with virtual functions, with a base whose padding a member could use, or with an attribute that
is not a literal alignment or a packing.
"""

from __future__ import annotations

import re

from ..common_ast import (
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .array_extents import (
    IntegerConstants,
    declare_enumerators,
    fold_integer_constant,
    integral_constant_declaration_value,
)
from .buffer_layout_import import RecordAttributes, declared_placement
from .function_templates import template_parameters
from .record_types import ANONYMOUS_PREFIXES, base_names, walk
from .record_union_sizes import UnionQueries

__all__ = ["Layouts", "fold_record_sizes", "operand_type", "adjusted_parameter"]

_LISTS = ("structs", "typedefs", "global_variables", "statements")
_SIZE_CALLS = {"sizeof": 0, "alignof": 1, "__alignof": 1, "__alignof__": 1}
_OFFSET_CALLS = ("offsetof", "__builtin_offsetof")
_POINTER = (8, 8)
# The CUDA SDK's public typedefs have the same size and alignment in bytes.
_CUDA_BFLOAT = {"nv_bfloat16": 2, "nv_bfloat162": 4}
_SCALARS = {
    **dict.fromkeys(("bool", "char", "int8_t", "uint8_t", "std::byte"), 1),
    **dict.fromkeys(("short", "int16_t", "uint16_t", "half", "__half", "_Float16"), 2),
    **dict.fromkeys(("int", "float", "int32_t", "uint32_t"), 4),
    **dict.fromkeys(("long", "double", "int64_t", "uint64_t", "size_t"), 8),
    **dict.fromkeys(("ptrdiff_t", "intptr_t", "uintptr_t"), 8),
}
_VECTOR = re.compile(
    r"(u?char|u?short|u?int|u?long|u?longlong|float|double|half|__half)([1-4])"
)
_LANES = {"half": 2, "__half": 2, "char": 1, "short": 2, "int": 4, "float": 4}
_INTEGER_WORDS = {"signed", "unsigned", "char", "short", "int", "long"}
_DROPPED = {"const", "volatile", "struct", "class", "union", "enum", "typename"}
_EXTENTS = re.compile(r"((?:\s*\[[^\[\]]*\])+)\s*$")
_ELEMENT = re.compile(r"\s*([A-Za-z_]\w*)((?:\s*\[[^\[\]]*\])+)\s*")


_OPENCL_SCALARS = {"uchar": 1, "ushort": 2, "uint": 4, "ulong": 8}
_OPENCL_VECTOR = re.compile(
    r"(?:cgl_)?(u?char|u?short|u?int|u?long|float|double|half)(2|3|4|8|16)"
)


def _round(value, alignment):
    return -(-value // alignment) * alignment


class Layouts:
    """The sizes and alignments of the types of ``program``.

    ``bit_places`` maps the ``id`` of each bit-field of the structures measured to its first bit and its width.
    """

    def __init__(self, program, language="CUDA"):
        self.is_opencl = language == "OpenCL"
        self.bfloat_aliases = set()
        if language == "CUDA" and any(
            getattr(header, "content", None) == "<cuda_bf16.h>"
            for header in getattr(program, "includes", None) or []
        ):
            self.bfloat_aliases.update(_CUDA_BFLOAT)
        self.bfloat_scopes = {}
        self.bfloat_lookups = set()
        self.records, self.aliases, self.enums = {}, {}, {}
        self.bit_places = {}
        self.constants = IntegerConstants(getattr(program, "functions", None))
        for name in _LISTS:
            for item in getattr(program, name, None) or []:
                self.declare(item)

    def declare(self, item):
        name = str(getattr(item, "name", "") or "")
        if self.bfloat_aliases:
            self.bfloat_aliases.discard(name)
        if isinstance(item, EnumNode):
            declare_enumerators(self.constants, item)
            self.enums[name] = str(
                getattr(item, "underlying_type", None) or self.enum_type(item)
            )
        elif isinstance(item, StructNode):
            if getattr(item, "has_body", True) and not template_parameters(item):
                self.records[name] = item
                for member in item.members or []:
                    # The HIP importer keeps an inner structure in the outer one.
                    if isinstance(member, StructNode) and getattr(member, "name", None):
                        self.records.setdefault(str(member.name), member)
                        self.records[f"{name}::{member.name}"] = member
        elif isinstance(item, TypeAliasNode):
            self.aliases[name] = item
        elif isinstance(item, VariableNode):
            value = integral_constant_declaration_value(item, self.constants)
            if value is not None:
                self.constants.declare(name, value)

    def enum_type(self, node):
        """The type of an enumeration that declares none: GCC and clang take ``unsigned`` without negative values."""
        if getattr(node, "is_scoped", False):
            return "int"
        for member in getattr(node, "members", None) or []:
            name = (
                member[0]
                if isinstance(member, tuple)
                else getattr(member, "name", None)
            )
            value = self.constants.lookup(name)
            if value is None or value[0] < 0:
                return "int"
        return "unsigned int"

    def bfloat_size(self, operand, function, *, sizeof):
        """Size of a CUDA bfloat type named directly by a layout query."""
        if not isinstance(operand, str) or operand not in self.bfloat_aliases:
            return None
        # C++ also accepts a variable, array or local alias here. Leave a
        # shadowed spelling to normal scope resolution, even across blocks.
        if function not in self.bfloat_scopes:
            names = self.bfloat_aliases.copy()
            for node in walk(function):
                name = getattr(node, "name", None)
                if isinstance(name, str) and not isinstance(node, FunctionCallNode):
                    names.discard(name)
                if isinstance(node, EnumNode) and not getattr(node, "is_scoped", False):
                    for member in node.members or ():
                        names.discard(
                            member[0]
                            if isinstance(member, tuple)
                            else getattr(member, "name", member)
                        )
            self.bfloat_scopes[function] = names
        if operand in self.bfloat_scopes[function]:
            return _CUDA_BFLOAT[operand]
        if sizeof:
            self.bfloat_lookups.add(operand)
        return None

    def layout(self, text, resolving=()):
        """``(size, alignment)`` in bytes of the type with the spelling ``text``, or ``None``."""
        text = " ".join(str(text or "").replace("&", " ").split())
        if "(*)" in text:
            return _POINTER
        extents = _EXTENTS.search(text)
        if extents is not None:
            element = self.layout(text[: extents.start()], resolving)
            for extent in re.findall(r"\[([^\[\]]*)\]", extents[1]):
                count = fold_integer_constant(extent.strip(), self.constants)
                count = count[0] if isinstance(count, tuple) else count
                if element is None or count is None:
                    return None
                element = element[0] * int(count), element[1]
            return element
        if "(" in text:
            return None
        if "*" in text:
            return _POINTER
        words = [word for word in text.split() if word not in _DROPPED]
        name = " ".join(words)
        if name in _SCALARS:
            return (_SCALARS[name],) * 2
        if words and set(words) <= _INTEGER_WORDS:
            kinds = [word for word in words if word in ("char", "short", "long")]
            return (_SCALARS[kinds[0] if kinds else "int"],) * 2
        if self.is_opencl and name in _OPENCL_SCALARS:
            return (_OPENCL_SCALARS[name],) * 2
        if self.is_opencl and (vector := _OPENCL_VECTOR.fullmatch(name)):
            # A vector is aligned to its size, which is that of four components for three (OpenCL C 3.0 6.3.5).
            size = _LANES.get(vector[1].removeprefix("u"), 8) * int(vector[2])
            return (size * 4 // 3 if vector[2] == "3" else size,) * 2
        vector = _VECTOR.fullmatch(name)
        if vector is not None and name not in self.records:
            size = _LANES.get(vector[1].removeprefix("u"), 8)
            lanes = int(vector[2])
            return size * lanes, size if lanes == 3 else min(size * lanes, 16)
        if name in resolving:
            return None
        if name in self.enums:
            return self.layout(self.enums[name], (*resolving, name))
        if name in self.records:
            placed = self.place(self.records[name], (*resolving, name))
            return None if placed is None else placed[:2]
        if name in self.aliases:
            alias = self.aliases[name]
            if getattr(alias, "declarator_type_suffix", ""):
                return None
            sizes = "".join(
                f"[{size}]" for size in getattr(alias, "array_sizes", ()) or ()
            )
            return self.layout(f"{alias.alias_type}{sizes}", (*resolving, name))
        return None

    def place(self, record, resolving):
        """``(size, alignment, {member: offset})`` of ``record``, or ``None``."""
        attributes = RecordAttributes.read(getattr(record, "attributes", None))
        if attributes.unmodelled or getattr(record, "has_virtual_functions", False):
            return None
        end, alignment, offsets = 0, 1, {}  # ``end`` in bits
        is_union = getattr(record, "is_union", False)
        for base in base_names(record):
            placed = self.layout(base, resolving)
            if placed is None or not self.fills(base, resolving):
                return None
            if self.is_empty(base):
                continue
            end = _round(end, placed[1] * 8) + placed[0] * 8
            alignment = max(alignment, placed[1])
        for member in getattr(record, "members", None) or []:
            if isinstance(member, FunctionNode):
                if "virtual" in (getattr(member, "qualifiers", None) or []):
                    return None
                continue
            if isinstance(member, (TypeAliasNode, EnumNode)) or (
                isinstance(member, StructNode) and getattr(member, "name", None)
            ):
                continue
            if "static" in (getattr(member, "qualifiers", None) or []):
                continue
            if getattr(member, "bitfield_width", None) is not None:
                placed = self.bit_field(member, 0 if is_union else end, resolving)
                if placed is None or attributes.pack:
                    return None
                end, aligned = max(end, placed[0]), placed[1]
                alignment = max(alignment, aligned)
                continue
            placed = self.member(member, attributes, resolving)
            if placed is None:
                return None
            size, aligned = placed
            start = 0 if is_union else _round(end, aligned * 8) // 8
            offsets[str(member.name)] = start
            end = max(end, (start + size) * 8)
            alignment = max(alignment, aligned)
        alignment = max(alignment, attributes.alignment)
        return max(_round(end, alignment * 8) // 8, 1), alignment, offsets

    def bit_field(self, member, end, resolving):
        """The bit behind the bit-field ``member``, which comes after bit ``end``, and its alignment, or ``None``.

        In the Itanium C++ ABI a field takes the next free bits, unless it would cross a boundary of its type.
        """
        width = fold_integer_constant(str(member.bitfield_width), self.constants)
        width = width[0] if isinstance(width, tuple) else width
        placed = self.layout(member.vtype, resolving)
        if width is None or placed is None or not 0 <= int(width) <= placed[0] * 8:
            return None
        width, unit = int(width), placed[0] * 8
        if width == 0 or end // unit != (end + width - 1) // unit:
            end = _round(end, unit)
        self.bit_places[id(member)] = end, width
        return end + width, placed[1] if str(member.name or "") else 1

    def member(self, member, attributes, resolving):
        """The size of ``member`` and its alignment in a structure with ``attributes``, or ``None``."""
        if (
            not isinstance(member, VariableNode)
            or getattr(member, "anonymous_aggregate", None) is not None
        ):
            return None
        own = declared_placement(member).attributes
        if getattr(member, "attributes", None):
            own = RecordAttributes.read(member.attributes)
        sizes = "".join(
            f"[{size}]" for size in getattr(member, "array_sizes", ()) or ()
        )
        placed = self.layout(f"{member.vtype}{sizes}", resolving)
        if "&" in str(member.vtype):
            # ``sizeof(int&)`` is the size of an ``int``, but the member is a pointer.
            placed = _POINTER
        if placed is None or own.unmodelled:
            return None
        aligned = min(placed[1], attributes.pack or placed[1])
        return placed[0], own.place(aligned)

    def is_empty(self, name):
        record = self.records.get(name)
        placed = None if record is None else self.place(record, (name,))
        return placed is not None and not placed[2] and not base_names(record)

    def fills(self, name, resolving):
        """Whether the base ``name`` ends with a member, so that no member of a derived structure is put in its end."""
        record = self.records.get(name)
        placed = None if record is None else self.place(record, (*resolving, name))
        if placed is None:
            return False
        if not placed[2]:
            return self.is_empty(name)
        last = max(placed[2], key=lambda item: placed[2][item])
        node = next(item for item in record.members if str(item.name) == last)
        size = self.member(node, RecordAttributes(), resolving)
        return size is not None and placed[2][last] + size[0] == placed[0]

    def offset(self, text, member):
        """The offset of ``member``, ``a`` or ``a.b``, in the structure ``text``, or ``None``."""
        total = 0
        for name in str(member).split("."):
            name = name.strip()
            for _level in range(8):
                if text not in self.aliases:
                    break
                text = str(self.aliases[text].alias_type).strip()
            found = self.member_place(text, name)
            if found is None:
                return None
            total, text = total + found[0], found[1]
        return total

    def member_place(self, text, name):
        """The offset and the type of the member ``name`` of the structure ``text``, or ``None``.

        The members of an unnamed union, whose name :mod:`.anonymous_members` gives, are members of the structure.
        """
        record = self.records.get(text)
        placed = None if record is None else self.place(record, (text,))
        if placed is None:
            return None
        types = {
            str(item.name): str(item.vtype).strip()
            for item in record.members
            if isinstance(item, VariableNode)
        }
        if name in placed[2]:
            return placed[2][name], types[name]
        for holder, start in placed[2].items():
            if holder.startswith(ANONYMOUS_PREFIXES):
                found = self.member_place(types[holder], name)
                if found is not None:
                    return start + found[0], found[1]
        return None

    def is_common(self, text):
        """Whether every target gives the type ``text`` the size it has here, so that a call of it can stay."""
        text = _EXTENTS.sub("", str(text)).strip()
        words = [word for word in text.split() if word not in _DROPPED]
        name = " ".join(words)
        vector = _VECTOR.fullmatch(name)
        return (
            "*" not in text
            and name not in self.records
            and name not in self.aliases
            and (vector is None or vector[2] != "3")
        )


def adjusted_parameter(text):
    """The type of a parameter that is declared as ``text``: ``short *`` for ``short[3]`` ([dcl.fct]p5)."""
    first = re.search(r"\[[^\[\]]*\]", text)
    if first is None or "&" in text or "(" in text or "<" in text[: first.start()]:
        return text
    rest = text[first.end() :].strip()
    return f"{text[: first.start()].strip()} {f'(*){rest}' if rest else '*'}"


def operand_type(operand, layouts, types, function):
    """The type that ``sizeof(operand)`` measures: the operand itself, or the type of the expression."""
    if not isinstance(operand, str):
        return types.type_of(operand, function)
    declared = types.declared_type(operand.strip(), function)
    if declared is not None:
        declaration = types.declaration(operand.strip(), function)
        if any(declaration is item for item in function.params or []):
            return adjusted_parameter(declared)
        return declared
    element = _ELEMENT.fullmatch(operand)
    if element is not None:
        # The CUDA parser reads ``sizeof(a[0])`` as the size of an array type.
        array = types.declared_type(element[1], function)
        if array is not None:
            for _extent in re.findall(r"\[", element[2]):
                extents = _EXTENTS.search(array)
                if extents is None:
                    head, star, tail = array.rpartition("*")
                    array = head + tail if star else ""
                else:
                    rest = re.sub(r"^\s*\[[^\[\]]*\]", "", extents[1])
                    array = array[: extents.start()] + rest
            return array or None
    return operand


def fold_record_sizes(program, types, language="CUDA"):
    """Write the sizes, alignments and offsets that ``program`` asks of its structures; ``types`` is a ``TypeReader``."""
    layouts = Layouts(program, language)
    unions = UnionQueries(layouts)
    functions = [
        item
        for name in ("functions", "kernels", "statements")
        for item in getattr(program, name, None) or []
        if isinstance(item, FunctionNode)
    ]
    for record in layouts.records.values():
        for name in ("members", "methods", "static_methods", "constructors"):
            for item in getattr(record, name, None) or []:
                if isinstance(item, FunctionNode):
                    functions.append(item)
    for function in functions:
        for node in walk(function.body):
            types.place = node
            for field, value in list(vars(node).items()):
                if isinstance(value, list):
                    for index, item in enumerate(value):
                        value[index] = _folded(item, layouts, types, function, unions)
                elif isinstance(value, FunctionCallNode):
                    setattr(
                        node, field, _folded(value, layouts, types, function, unions)
                    )
    types.place = None

    # A local declaration can hide the SDK name for only part of a function.
    # Give the existing lexical sizeof resolver the outer typedef as well.
    for name in sorted(layouts.bfloat_lookups):
        program.typedefs.append(TypeAliasNode(f"__{name}", name))
    unions.discard_measured_only(program)


def _folded(call, layouts, types, function, unions):
    if not isinstance(call, FunctionCallNode) or not isinstance(call.name, str):
        return call
    arguments = call.args or []
    if call.name in _OFFSET_CALLS and len(arguments) == 2:
        if not isinstance(arguments[0], str) or not isinstance(arguments[1], str):
            return call
        offset = layouts.offset(arguments[0].strip(), arguments[1])
        if offset is None:
            offset = unions.query(arguments[0].strip(), 2, arguments[1].strip())
        return call if offset is None else str(offset)
    index = _SIZE_CALLS.get(call.name)
    if index is None or len(arguments) != 1:
        return call
    if layouts.bfloat_aliases:
        size = layouts.bfloat_size(arguments[0], function, sizeof=index == 0)
        if size is not None:
            return str(size)
    text = operand_type(arguments[0], layouts, types, function)
    # No other pass knows a member without an object, as in ``sizeof(Block::size)``.
    named = arguments[0]
    member = isinstance(named, str) and "::" in named and text != named
    if text is None or (index == 0 and not member and layouts.is_common(text)):
        return call
    placed = layouts.layout(text)
    result = unions.query(text, index) if placed is None else placed[index]
    return call if result is None else str(result)
