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

import operator
import re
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


# Integer constant expressions of array lengths, enumerators and case labels. C division truncates.
_FOLDED = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": lambda a, b: abs(a) // b * (1 if a >= 0 else -1),
    "%": lambda a, b: abs(a) % b * (1 if a >= 0 else -1),
    "<<": operator.lshift,
    ">>": operator.rshift,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}


@dataclass(frozen=True)
class CLType:
    """An OpenCL C type: ``kind`` is ``void``, ``value``, ``struct``, ``array``, ``pointer`` or an opaque object.

    A ``pipe`` carries its packet type in ``element`` and its access qualifier in ``space``.

    ``value`` is the scalar or vector of a ``value`` type; ``name`` is a structure's name; ``element`` is the element
    of an array or the pointee of a pointer; ``size`` is an array's length (``None`` when it is runtime-sized); and
    ``space`` is a pointer's address space (``__global``, ``__local``, ``__constant`` or ``""``, the generic space
    of a pointer to a private variable). ``const`` marks a pointer to read-only data. An ``image`` has its dimensions
    as ``name``, what a read gives as ``value`` and its access as ``space``, and is ``combined`` with a sampler when it is a
    GLSL ``sampler2D``. A ``matrix`` has ``size`` columns
    of the vector type ``element``. A structure member may be ``packed`` or ``stored`` as another type, and an array's
    elements 16 bytes apart (``slots``, or ``flat`` as one array of scalars): see :mod:`.opencl_layouts`.
    """

    kind: str
    value: HubType | None = None
    name: str | None = None
    element: CLType | None = None
    size: int | None = None
    space: str | None = None
    const: bool = False
    packed: bool = False
    slots: bool = False
    flat: bool = False
    stored: CLType | None = None
    combined: bool = False
    # Qualifies the pointee. A derived pointer must still access volatile memory.
    volatile: bool = False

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
EVENT = CLType("event")
RESERVE_ID = CLType("reservation")
QUEUE = CLType("queue_t")
CLK_EVENT = CLType("clk_event_t")
NDRANGE = CLType("ndrange_t")
ENQUEUE_TYPES = {t.kind: t for t in (QUEUE, CLK_EVENT, NDRANGE)}
NULL = CLType(
    "null"
)  # The value of a null pointer, which a pointer of any type can have.


def value(kind: str, bits: int, lanes: int = 1) -> CLType:
    return CLType("value", HubType(kind, bits, lanes))


BOOL = value("b", 1)
FLOAT = value("f", 32)
INT = value("i", 32)
UINT = value("u", 32)
# Preserve the device ABI in declarations. Use the widest possible size_t
# for conversions to fixed-width CrossGL types so a 64-bit ID is never cut short.
SIZE_T = CLType("value", HubType("u", 64), name="size_t")
SAMPLER = CLType("sampler")
# CrossGL's texture and image types: the kind of the lanes a read gives, the declaration and the dimensions.
_IMAGE_NAME = re.compile(
    r"([iu]?)(texture|sampler|image)(1D|2D|3D|1DArray|2DArray|Buffer|2DMS|2DMSArray)"
)
_IMAGE_DIMENSIONS = {
    "1D": "1d",
    "2D": "2d",
    "3D": "3d",
    "1DArray": "1d_array",
    "2DArray": "2d_array",
    "Buffer": "1d_buffer",
    "2DMS": "2d_msaa",
    "2DMSArray": "2d_array_msaa",
}


def image_type(name: str):
    """The type a texture, storage image or sampler name such as ``utexture2D`` or ``sampler2D`` denotes, or None.

    A storage image has no access until the program's uses give it one.
    """
    if name in ("sampler", "SamplerState"):
        return SAMPLER
    match = _IMAGE_NAME.fullmatch(name)
    if match is None:
        return None
    kind, form, dimensions = match.groups()
    multisampled = dimensions in ("2DMS", "2DMSArray")
    if multisampled and form == "image":
        # OpenCL C's shared multisample images are read-only.
        return None
    return CLType(
        "image",
        value=HubType(kind or "f", 32, 4),
        name=_IMAGE_DIMENSIONS[dimensions],
        space=None if form == "image" else "__read_only",
        combined=form == "sampler" and dimensions != "Buffer" and not multisampled,
    )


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
    if t.kind == "event":
        return "event_t"
    if t.kind in ENQUEUE_TYPES:
        return t.kind
    if t.kind == "reservation":
        return "reserve_id_t"
    if t.kind == "pipe":
        return f"{t.space} pipe {spell(t.element)}"
    if t.kind == "struct":
        return t.name
    if t.kind == "matrix":
        return f"cgl_{scalar_name(t.element)}{t.size}x{t.element.lanes}"
    if t.kind == "value" and t.name == "size_t":
        return "size_t"
    if t.kind == "value" and t.packed:
        return f"cgl_packed_{scalar_name(t)}{t.value.lanes}"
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
    parts = ["volatile"] if t.volatile else []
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
    if t.kind == "array" and t.element.kind in ("image", "sampler"):
        if t.size is None:
            refuse(f"image: the array of textures '{name}' has no length")
        return ", ".join(declaration(t.element, f"{name}_{k}") for k in range(t.size))
    if t.kind == "sampler":
        return f"sampler_t {name}"
    if t.kind == "image":
        text = f"{t.space} image{t.name}_t {name}"
        return f"{text}, sampler_t {name}_sampler" if t.combined else text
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
    if isinstance(node, A.UnaryOpNode) and node.operator in ("-", "+"):
        operand = literal_int(node.operand, constants)
        if operand is not None:
            return -operand if node.operator == "-" else operand
    if isinstance(node, A.BinaryOpNode) and node.operator in _FOLDED:
        left = literal_int(node.left, constants)
        right = literal_int(node.right, constants)
        if left is None or right is None:
            return None
        if node.operator in ("/", "%", "<<", ">>") and right <= 0:
            return None
        return _FOLDED[node.operator](left, right)
    return None


def _element_type(node, structs, constants):
    t = convert_type(node, structs, constants)
    if t.kind == "pipe":
        refuse("type: a pipe cannot be the element of an array or pointer")
    return t


def convert_type(node, structs, constants) -> CLType:
    """The :class:`CLType` a CrossGL ``TypeNode`` denotes, or a refusal naming it."""
    if node is None:
        refuse("type: a declaration has no type")
    if isinstance(node, A.PrimitiveType) and node.name == "void":
        return VOID
    if isinstance(node, A.ArrayType):
        element = _element_type(node.element_type, structs, constants)
        if node.size is None:
            return CLType("array", element=element, size=None)
        size = literal_int(node.size, constants)
        if size is None or size <= 0:
            refuse(
                f"type: the array length {node.size!r} is not a positive integer constant"
            )
        return CLType("array", element=element, size=size)
    if isinstance(node, A.PointerType):
        element = _element_type(node.pointee_type, structs, constants)
        return CLType("pointer", element=element, space="", const=not node.is_mutable)
    if isinstance(node, A.NamedType) and node.name == "ptr" and node.generic_args:
        element = _element_type(node.generic_args[-1], structs, constants)
        return CLType("pointer", element=element, space="")
    if isinstance(node, A.MatrixType):
        element = convert_type(node.element_type, structs, constants)
        if not (element.is_scalar and element.is_float):
            refuse(f"type: {_type_text(node)} is not a floating-point matrix")
        return CLType(
            "matrix", element=element.with_lanes(int(node.rows)), size=int(node.cols)
        )
    name = getattr(node, "name", None)
    if isinstance(node, (A.NamedType, A.PrimitiveType)) and name in structs:
        if isinstance(structs[name], CLType):
            return structs[name]  # an enumeration's underlying type
        if getattr(node, "generic_args", None):
            refuse(f"type: the generic structure {name} has no OpenCL C spelling")
        return CLType("struct", name=name)
    if name == "event_t":
        return EVENT
    if name in ENQUEUE_TYPES:
        if getattr(node, "generic_args", None):
            refuse(f"type: {name} cannot take type arguments")
        return ENQUEUE_TYPES[name]
    if name == "reserve_id_t":
        if getattr(node, "generic_args", None):
            refuse("type: reserve_id_t cannot take type arguments")
        return RESERVE_ID
    if name in ("opencl_read_pipe", "opencl_write_pipe"):
        args = getattr(node, "generic_args", None)
        if not args or len(args) != 1:
            refuse(f"type: {name} needs one packet type")
        packet = convert_type(args[0], structs, constants)
        if not (packet.is_integer or packet.is_float or packet.kind == "struct"):
            refuse(f"type: {name} needs a numeric or structure packet type")
        access = "read_only" if name == "opencl_read_pipe" else "write_only"
        return CLType("pipe", element=packet, space=access)
    if name == "size_t":
        return SIZE_T
    image = image_type(str(name)) if name else None
    if image is not None:
        return image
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
