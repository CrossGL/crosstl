"""OpenCL C spellings of CrossGL types.

A CrossGL value type is a :class:`~..semantics.hub_types.HubType` (a scalar or vector of a signed, unsigned,
floating-point or boolean kind); aggregates are structures, fixed-size arrays and the pointers that buffers, out
parameters and workgroup arrays become. :class:`CLType` holds either. OpenCL C 3.0 (section 6.3) has every CrossGL
scalar (``bool``, ``char``/``uchar``, ``short``/``ushort``, ``int``/``uint``, ``long``/``ulong``, ``half``,
``float``, ``double``) and vectors of 2, 3 and 4 numeric lanes, but no vectors of ``bool`` and no matrices. A
``bvec`` is an ``int`` vector whose lanes are ``-1`` for true and ``0`` for false, which is what OpenCL C's own vector
comparisons give (section 6.5.6) and what ``any``, ``all`` and ``select`` read (section 6.15.6); :func:`lane` and
``opencl_builtins.convert`` turn its lanes into ``bool`` values and back. A matrix is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .. import ast as A
from ..semantics.hub_types import HubType, type_from_node
from .opencl_refusals import refuse

__all__ = [
    "CLType",
    "VOID",
    "BOOL",
    "INT",
    "UINT",
    "FLOAT",
    "value",
    "scalar_name",
    "spell",
    "lane",
    "declaration",
    "convert_type",
    "literal_int",
]

_SCALAR_NAMES = {
    ("f", 16): "half",
    ("f", 32): "float",
    ("f", 64): "double",
    ("i", 8): "char",
    ("u", 8): "uchar",
    ("i", 16): "short",
    ("u", 16): "ushort",
    ("i", 32): "int",
    ("u", 32): "uint",
    ("i", 64): "long",
    ("u", 64): "ulong",
    ("b", 1): "bool",
}


@dataclass(frozen=True)
class CLType:
    """An OpenCL C type: ``kind`` is ``void``, ``value``, ``struct``, ``array`` or ``pointer``.

    ``value`` is the scalar or vector of a ``value`` type; ``name`` is a structure's name; ``element`` is the element
    of an array or the pointee of a pointer; ``size`` is an array's length (``None`` when it is runtime-sized); and
    ``space`` is a pointer's address space (``__global``, ``__local``, ``__constant`` or ``""``, the generic space
    of a pointer to a private variable). ``const`` marks a pointer to read-only data.
    """

    kind: str
    value: HubType | None = None
    name: str | None = None
    element: CLType | None = None
    size: int | None = None
    space: str | None = None
    const: bool = False

    @property
    def is_value(self) -> bool:
        return self.kind == "value"

    @property
    def is_scalar(self) -> bool:
        return self.kind == "value" and self.value.lanes == 1

    @property
    def is_vector(self) -> bool:
        return self.kind == "value" and self.value.lanes > 1

    @property
    def lanes(self) -> int:
        return self.value.lanes if self.kind == "value" else 0

    @property
    def is_float(self) -> bool:
        return self.kind == "value" and self.value.kind == "f"

    @property
    def is_integer(self) -> bool:
        return self.kind == "value" and self.value.kind in ("i", "u")

    @property
    def is_bool(self) -> bool:
        return self.kind == "value" and self.value.kind == "b"

    def scalar(self) -> CLType:
        return CLType("value", self.value.scalar)

    def with_lanes(self, lanes: int) -> CLType:
        return CLType("value", self.value.with_lanes(lanes))


VOID = CLType("void")


def value(kind: str, bits: int, lanes: int = 1) -> CLType:
    return CLType("value", HubType(kind, bits, lanes))


BOOL = value("b", 1)
INT = value("i", 32)
UINT = value("u", 32)
FLOAT = value("f", 32)


def scalar_name(t: CLType) -> str:
    """The OpenCL C name of the scalar type of the value type ``t``."""
    name = _SCALAR_NAMES.get((t.value.kind, t.value.bits))
    if name is None:
        refuse(f"type: a {t.value.bits}-bit {t.value.kind} scalar has no OpenCL C type")
    return name


def spell(t: CLType) -> str:
    """The OpenCL C spelling of a value or structure type (arrays and pointers are spelled by :func:`declaration`)."""
    if t.kind == "void":
        return "void"
    if t.kind == "struct":
        return t.name
    if t.kind == "value":
        if t.value.lanes == 1:
            return scalar_name(t)
        return f"{'int' if t.is_bool else scalar_name(t)}{t.value.lanes}"
    if t.kind == "pointer":
        return _pointer_prefix(t) + "*"
    refuse("type: an array type has no OpenCL C spelling outside a declaration")


def lane(text: str, component: str, t: CLType):
    """The text and type of one lane of the vector ``text``; ``component`` is ``x`` or ``s0``."""
    if t.is_bool:
        return f"({text}.{component} != 0)", BOOL
    return f"{text}.{component}", t.scalar()


def _pointer_prefix(t: CLType) -> str:
    parts = []
    if t.space:
        parts.append(t.space)
    if t.const:
        parts.append("const")
    element = t.element
    if element.kind in ("array", "pointer"):
        refuse("type: a pointer to an array or pointer has no OpenCL C kernel spelling")
    parts.append(spell(element))
    return " ".join(parts)


def declaration(t: CLType, name: str) -> str:
    """The declarator of ``name`` with type ``t``: ``float a[3]``, ``__global float* p`` or ``float4 v``."""
    suffix = ""
    while t.kind == "array":
        if t.size is None:
            refuse(f"type: the runtime-sized array '{name}' is not a buffer")
        suffix += f"[{t.size}]"
        t = t.element
    if t.kind == "pointer":
        return f"{_pointer_prefix(t)}* {name}{suffix}"
    return f"{spell(t)} {name}{suffix}"


def literal_int(node, constants) -> int | None:
    """The value of an integer literal or of a constant that names one, or ``None``."""
    if isinstance(node, int):
        return node
    if isinstance(node, str) and node.strip().isdigit():
        return int(node)
    if isinstance(node, str) and node.strip() in constants:
        return literal_int(constants[node.strip()], constants)
    if isinstance(node, A.LiteralNode):
        text = str(node.value).rstrip("uUlL")
        try:
            return int(text, 0)
        except ValueError:
            return None
    if isinstance(node, A.IdentifierNode) and node.name in constants:
        return literal_int(constants[node.name], constants)
    return None


def convert_type(node, structs, constants) -> CLType:
    """The :class:`CLType` a CrossGL ``TypeNode`` denotes, or a refusal naming it."""
    if node is None:
        refuse("type: a declaration has no type")
    if isinstance(node, A.PrimitiveType) and node.name == "void":
        return VOID
    if isinstance(node, A.ArrayType):
        element = convert_type(node.element_type, structs, constants)
        if node.size is None:
            return CLType("array", element=element, size=None)
        size = literal_int(node.size, constants)
        if size is None or size <= 0:
            refuse(
                f"type: the array length {node.size!r} is not a positive integer constant"
            )
        return CLType("array", element=element, size=size)
    if isinstance(node, A.PointerType):
        element = convert_type(node.pointee_type, structs, constants)
        return CLType("pointer", element=element, space="", const=not node.is_mutable)
    if isinstance(node, A.MatrixType):
        refuse(f"type: {_type_text(node)}: OpenCL C has no matrix types")
    name = getattr(node, "name", None)
    if isinstance(node, (A.NamedType, A.PrimitiveType)) and name in structs:
        if getattr(node, "generic_args", None):
            refuse(f"type: the generic structure {name} has no OpenCL C spelling")
        return CLType("struct", name=name)
    hub = type_from_node(node)
    if hub is not None:
        if hub.lanes not in (1, 2, 3, 4):
            refuse(f"type: {_type_text(node)} has {hub.lanes} lanes")
        t = CLType("value", hub)
        spell(t)
        return t
    refuse(f"type: {_type_text(node)} has no OpenCL C spelling")


def with_space(t: CLType, space: str, const: bool = False) -> CLType:
    return replace(t, space=space, const=const)


def _type_text(node) -> str:
    name = getattr(node, "name", None)
    if name:
        return str(name)
    if isinstance(node, A.MatrixType):
        return f"mat{node.cols}x{node.rows}"
    return type(node).__name__
