"""Where the host places the data of a CUDA or HIP artifact: its kernel parameters, its globals and their layouts.

CrossTL's CUDA and HIP output has no descriptor sets. A buffer is a kernel parameter or a pointer in device memory, a
uniform block is a list of ``__constant__`` variables, and a storage block is a structure whose last member may point to
its runtime array. This module reads those declarations from the artifact. It also converts the bytes of a block between
the layout of the source language (std140, std430 or HLSL registers) and the one of the C++ declarations.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

__all__ = [
    "InterfaceError",
    "KernelInterface",
    "KernelParameter",
    "Layout",
    "Member",
    "Resource",
    "convert",
    "read_interface",
]

POINTER_SIZE = 8

_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_METADATA = re.compile(r"^// CrossGL resource metadata: (.*)$", re.MULTILINE)
_STRUCT = re.compile(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*;")
_KERNEL = r"__global__\s+void\s+(?:__\w+__\s*\([^()]*\)\s*)*{}\s*\("
_DECLARATION = re.compile(
    r"^(?P<type>[\w\s:]+?)\s*(?P<pointer>[*&]?)\s*(?P<name>\w+)\s*(?P<dims>(?:\[[^\[\]]*\]\s*)*)$"
)
_QUALIFIERS = re.compile(
    r"\b(?:const|volatile|struct|__restrict__|__device__|__constant__|extern)\b"
)
_SCALAR_SIZES = {
    "bool": 1,
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "uchar": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "unsigned short": 2,
    "ushort": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "int": 4,
    "unsigned int": 4,
    "uint": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "long long": 8,
    "unsigned long long": 8,
    "longlong": 8,
    "ulonglong": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
}
_VECTOR = re.compile(
    r"(char|uchar|short|ushort|int|uint|float|longlong|ulonglong|double)([234])$"
)
_MATRIX = re.compile(r"(float|double)([234])x([234])$")


class InterfaceError(ValueError):
    """A declaration of the artifact that the host cannot fill."""


@dataclass(frozen=True)
class KernelParameter:
    """One parameter of the kernel. ``by_address`` holds for pointers and references."""

    name: str
    by_address: bool


@dataclass(frozen=True)
class Member:
    """A variable, or a member of a structure. ``dims`` are its array dimensions, and ``pointer`` says that it points."""

    name: str
    type_name: str
    dims: tuple[int, ...] = ()
    pointer: bool = False


@dataclass(frozen=True)
class Resource:
    """A resource that the artifact declares outside its functions, with the variables that hold it."""

    name: str
    kind: str
    set: int | None
    binding: int | None
    register: str | None
    layout: str | None
    variables: tuple[Member, ...]


@dataclass(frozen=True)
class KernelInterface:
    """What the host fills before it launches the kernel."""

    parameters: tuple[KernelParameter, ...]
    resources: tuple[Resource, ...] = ()
    structures: dict[str, tuple[Member, ...]] = field(default_factory=dict)
    constants: dict[str, str] = field(default_factory=dict)
    variables: dict[str, Member] = field(default_factory=dict)


@dataclass(frozen=True)
class Layout:
    """The rules that place the members of a block: ``c``, ``std140``, ``std430`` or ``hlsl``.

    ``vector_alignment`` is the largest alignment of a four-component vector in C++: 16 bytes in CUDA, 32 in HIP.
    """

    name: str
    vector_alignment: int = 16


def _aligned(offset: int, alignment: int) -> int:
    return -(-offset // alignment) * alignment


def _member(declaration: str) -> Member:
    text = " ".join(_QUALIFIERS.sub(" ", declaration).split())
    found = _DECLARATION.match(text)
    if found is None:
        raise InterfaceError(f"The declaration '{text}' cannot be read.")
    dims = []
    for dimension in re.findall(r"\[([^\[\]]*)\]", found["dims"]):
        if not dimension.strip().isdigit():
            raise InterfaceError(f"The array size of '{text}' is no number.")
        dims.append(int(dimension))
    return Member(
        found["name"],
        found["type"].strip(),
        tuple(dims),
        found["pointer"] == "*",
    )


def _parameters(code: str, entry_point: str) -> tuple[KernelParameter, ...]:
    found = re.search(_KERNEL.format(re.escape(entry_point)), code)
    if found is None:
        raise InterfaceError(f"The artifact defines no kernel named {entry_point}.")
    depth, end = 1, found.end()
    while depth and end < len(code):
        depth += {"(": 1, ")": -1}.get(code[end], 0)
        end += 1
    text = code[found.end() : end - 1].strip()
    parameters = []
    for parameter in text.split(",") if text else ():
        name = re.search(r"(\w+)\s*$", parameter)
        if name is None:
            raise InterfaceError(f"The kernel parameter '{parameter}' cannot be read.")
        parameters.append(
            KernelParameter(name[1], "*" in parameter or "&" in parameter)
        )
    return tuple(parameters)


def _resources(source: str) -> Iterator[Resource]:
    for found in _METADATA.finditer(source):
        fields = dict(item.split("=", 1) for item in found[1].split() if "=" in item)
        # The variables of the resource end at the first blank line.
        text = re.split(r"\n\s*\n", source[found.end() :], maxsplit=1)[0]
        variables = []
        for declaration in _COMMENT.sub(" ", text).split(";")[:-1]:
            if re.search(r"__(?:device|constant)__", declaration) is None:
                break
            if "(" in declaration:
                break
            variables.append(declaration)
        numbers = [
            int(fields[key]) if fields.get(key, "").isdigit() else None
            for key in ("set", "binding")
        ]
        try:
            members = tuple(_member(text) for text in variables)
        except InterfaceError:
            members = ()
        yield Resource(
            name=fields.get("name", ""),
            kind=fields.get("kind", ""),
            set=numbers[0],
            binding=numbers[1],
            register=fields.get("register"),
            layout=fields.get("layout"),
            variables=members,
        )


def read_interface(source: str, entry_point: str) -> KernelInterface:
    """The interface of the kernel ``entry_point`` in the CUDA or HIP artifact ``source``."""
    code = _COMMENT.sub(" ", source)
    structures = {}
    for name, body in _STRUCT.findall(code):
        try:
            structures[name] = tuple(
                _member(member) for member in body.split(";") if member.strip()
            )
        except InterfaceError:
            # A helper structure with functions. It is refused only where a resource has its type.
            continue
    variables = {}
    for declaration in re.findall(
        r"^(__(?:constant|device)__[^;(){}=]*);", code, re.MULTILINE
    ):
        try:
            member = _member(declaration)
        except InterfaceError:
            continue
        variables[member.name] = member
    constants = dict(
        re.findall(r"^const\s+[\w ]+?\s(\w+)\s*=\s*([^;]+);", code, re.MULTILINE)
    )
    return KernelInterface(
        parameters=_parameters(code, entry_point),
        resources=tuple(_resources(source)),
        structures=structures,
        constants=constants,
        variables=variables,
    )


# A leaf is a run of bytes at an offset, with whether it holds a truth value.
_Leaf = tuple[int, int, bool]


class _Placement:
    """Places the values of one type by the rules of one layout."""

    def __init__(self, layout: Layout, structures: dict[str, tuple[Member, ...]]):
        self.layout = layout
        self.structures = structures
        self.rounds = layout.name in {"std140", "hlsl"}

    def size_and_alignment(self, type_name, dims) -> tuple[int, int]:
        if dims:
            size, alignment = self.size_and_alignment(type_name, dims[1:])
            if self.rounds:
                alignment = _aligned(alignment, 16)
            stride = _aligned(size, alignment)
            if self.layout.name == "hlsl":
                # The last element leaves the rest of its register to the next member.
                return stride * (dims[0] - 1) + size, alignment
            return stride * dims[0], alignment
        scalar = _SCALAR_SIZES.get(type_name)
        if scalar is not None:
            if type_name == "bool" and self.layout.name != "c":
                scalar = 4
            return scalar, scalar
        vector = _VECTOR.match(type_name)
        if vector is not None:
            return self._vector(_SCALAR_SIZES.get(vector[1], 8), int(vector[2]))
        matrix = _MATRIX.match(type_name)
        if matrix is not None:
            scalar = _SCALAR_SIZES[matrix[1]]
            columns, rows = int(matrix[2]), int(matrix[3])
            if self.layout.name == "c":
                return scalar * columns * rows, scalar
            return self._columns(scalar, columns, rows)
        members = self.structures.get(type_name)
        if members is None:
            raise InterfaceError(f"The layout of the type '{type_name}' is not known.")
        end, alignment = 0, 16 if self.rounds else 1
        for offset, member in self.members(members):
            size, member_alignment = self.size_and_alignment(
                member.type_name, member.dims
            )
            end = offset + size
            alignment = max(alignment, member_alignment)
        if self.layout.name != "hlsl":
            end = _aligned(end, alignment)
        return end, alignment

    def _vector(self, scalar: int, width: int) -> tuple[int, int]:
        if self.layout.name == "hlsl":
            return scalar * width, scalar
        if width == 3:
            return scalar * 3, scalar if self.layout.name == "c" else scalar * 4
        alignment = scalar * width
        if self.layout.name == "c":
            alignment = min(alignment, self.layout.vector_alignment)
        return scalar * width, alignment

    def _columns(self, scalar: int, columns: int, rows: int) -> tuple[int, int]:
        size, alignment = self._vector(scalar, rows)
        if self.rounds:
            alignment = _aligned(alignment, 16)
        stride = _aligned(size, alignment)
        if self.layout.name == "hlsl":
            return stride * (columns - 1) + size, alignment
        return stride * columns, alignment

    def members(self, members) -> Iterator[tuple[int, Member]]:
        offset = 0
        for member in members:
            if member.pointer:
                size = alignment = POINTER_SIZE
                if self.layout.name != "c":
                    # A runtime array starts where its first element does.
                    size = 0
                    alignment = self.size_and_alignment(member.type_name, (1,))[1]
            else:
                size, alignment = self.size_and_alignment(member.type_name, member.dims)
            offset = _aligned(offset, alignment)
            if (
                self.layout.name == "hlsl"
                and not member.dims
                and offset // 16 != (offset + max(size, 1) - 1) // 16
            ):
                offset = _aligned(offset, 16)
            yield offset, member
            offset += size

    def leaves(self, type_name, dims, base) -> Iterator[_Leaf]:
        if dims:
            size, alignment = self.size_and_alignment(type_name, dims[1:])
            if self.rounds:
                alignment = _aligned(alignment, 16)
            stride = _aligned(size, alignment)
            for index in range(dims[0]):
                yield from self.leaves(type_name, dims[1:], base + index * stride)
            return
        matrix = _MATRIX.match(type_name)
        if matrix is not None:
            scalar = _SCALAR_SIZES[matrix[1]]
            columns, rows = int(matrix[2]), int(matrix[3])
            stride = scalar * rows
            if self.layout.name != "c":
                stride = self._columns(scalar, columns, rows)[0]
                if self.layout.name == "hlsl":
                    stride = _aligned(scalar * rows, 16)
                else:
                    stride //= columns
            for column in range(columns):
                yield base + column * stride, scalar * rows, False
            return
        members = self.structures.get(type_name)
        if type_name in _SCALAR_SIZES or members is None:
            size, _ = self.size_and_alignment(type_name, ())
            yield base, size, type_name == "bool"
            return
        for offset, member in self.members(members):
            if member.pointer:
                raise InterfaceError(
                    f"The member '{member.name}' of '{type_name}' is a pointer."
                )
            yield from self.leaves(member.type_name, member.dims, base + offset)


def size_of(type_name, dims, layout: Layout, structures) -> int:
    """The bytes of a variable of ``type_name[dims]`` in ``layout``."""
    return _Placement(layout, structures).size_and_alignment(type_name, dims)[0]


def stride_of(type_name, layout: Layout, structures) -> int:
    """The bytes from one element of an array of ``type_name`` to the next in ``layout``."""
    size, alignment = _Placement(layout, structures).size_and_alignment(type_name, ())
    if layout.name in {"std140", "hlsl"}:
        alignment = _aligned(alignment, 16)
    return _aligned(size, alignment)


def offsets_of(members, layout: Layout, structures) -> list[tuple[int, Member]]:
    """The offset of each member of a block or structure in ``layout``."""
    return list(_Placement(layout, structures).members(members))


def convert(
    data, type_name, dims, layouts: tuple[Layout, Layout], structures, target=None
):
    """The value ``data`` of ``type_name[dims]`` in the first of ``layouts``, rewritten in the second.

    ``target`` holds the bytes to write into, so that its padding stays as it is.
    """
    source, wanted = (_Placement(layout, structures) for layout in layouts)
    result = bytearray(
        wanted.size_and_alignment(type_name, dims)[0] if target is None else target
    )
    pairs = zip(
        source.leaves(type_name, dims, 0),
        wanted.leaves(type_name, dims, 0),
        strict=True,
    )
    for (start, size, truth), (place, length, _) in pairs:
        piece = bytes(data[start : start + size])
        if truth and size != length:
            piece = int(any(piece)).to_bytes(length, "little")
        result[place : place + length] = piece
    return bytes(result)
